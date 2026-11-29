"""Refinement step 7: build the buyer x CPV group x quarter panel (whiteboard step 1 "Out", step 2 input).

Unit: one row per (buyer, 4-digit medtech CPV group, cutoff date). Cutoffs are the first day of each quarter,
2018-01-01 to 2026-10-01, plus 2026-12-01 for the live outlook. Every feature uses only notices published
before the cutoff. Rows exist for pairs with any notice in the 6 years before the cutoff.

Targets: y6 / y12 = the buyer publishes a medtech CALL (TED cn-*) in that CPV group within 6 / 12 months.

Feature families (prefix tells the family):
  A_  the obvious clock (whiteboard signal A): calls and awards in the pair, time since the last one, the pair's
      usual interval and how "due" it is, calls 2-5 years ago (fixed-term contract anniversaries), eForms contract
      end dates (from about Nov 2023 only), imaging awards 7-10 years ago (equipment cycle), buyer size, country.
  Bd_ in-data extra signals (whiteboard signal B): PINs and market consultations, modifications and corrigenda,
      direct awards (VEAT), EU funds, framework use, single-bid history.
  Br_ regional external prior from iteration 1: the B families that held up there (imaging installed base,
      economy and fiscal room, EU cohesion health money), taken as of t-2, by the buyer's NUTS2 region.

UK buyers are left out: they left TED at Brexit (1 Jan 2021), so their later years are missing.
Buyer identity is country + normalised name, because pre-eForms TED notices have no buyer id (guess: name
variants of one buyer stay split; the 'buyer-identifier' field could merge them for 2024+)."""
import glob, json, os, pathlib, re, unicodedata
import numpy as np, pandas as pd
from jsonl_io import jsonl_files, open_jsonl

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = ROOT / "data_raw" / "ted_buyer"
ISO3 = {"AUT": "AT", "BEL": "BE", "BGR": "BG", "HRV": "HR", "CYP": "CY", "CZE": "CZ", "DNK": "DK", "EST": "EE",
        "FIN": "FI", "FRA": "FR", "DEU": "DE", "GRC": "EL", "HUN": "HU", "ISL": "IS", "IRL": "IE", "ITA": "IT",
        "LVA": "LV", "LTU": "LT", "LUX": "LU", "MLT": "MT", "NLD": "NL", "NOR": "NO", "POL": "PL", "PRT": "PT",
        "ROU": "RO", "SVK": "SK", "SVN": "SI", "ESP": "ES", "SWE": "SE", "CHE": "CH", "GBR": "GB", "LIE": "LI",
        "MKD": "MK", "SRB": "RS", "MNE": "ME", "ALB": "AL", "TUR": "TR", "UKR": "UA", "MDA": "MD", "GEO": "GE"}
CUTOFFS = list(pd.date_range("2018-01-01", "2026-10-01", freq="QS")) + [pd.Timestamp("2026-12-01")]
LOOKBACK_Y = 6
REGIONAL_B = ["imaging", "economy", "cohesion"]   # families with a gain over placebo in both iteration 1 splits
# national files in notice schema (file name prefix before the last "_"); see notice_files()
NATIONAL_SOURCES = {"france", "netherlands", "pl_bzp", "poland", "it_cig", "italy", "spain", "romania",
                    "portugal", "ted_bulk"}
TED_API_START = "2016-11-01"  # first month of the step 6 pull


def norm_name(s):
    if not isinstance(s, str):
        return None
    s = unicodedata.normalize("NFKD", s.replace("&quot;", '"').replace("&amp;", "&"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s or None


def cpv_groups(codes):
    out = set()
    for c in codes if isinstance(codes, list) else []:
        c = str(c).split("-")[0].strip()  # French and Dutch portals append the check digit: "33140000-0"
        if c.startswith("331"):
            out.add(c[:4])
        elif c == "33000000":
            out.add("3300")
    return sorted(out)


def first(x):
    return x[0] if isinstance(x, list) and x else (x if isinstance(x, str) else None)


def lot_end_dates(x, pub):
    """Contract end per lot: explicit end date, else start/pub date + duration. eForms only."""
    ends = [pd.to_datetime(e[:10], errors="coerce") for e in x.get("contract-duration-end-date-lot") or []]
    ends = [e for e in ends if pd.notna(e)]
    if ends:
        return ends
    vals, units = x.get("duration-period-value-lot") or [], x.get("duration-period-unit-lot") or []
    starts = [pd.to_datetime(s[:10], errors="coerce") for s in x.get("contract-duration-start-date-lot") or []]
    concl = [pd.to_datetime(s[:10], errors="coerce") for s in x.get("contract-conclusion-date") or []]
    base = next((s for s in starts + concl if pd.notna(s)), pub)
    out = []
    for i, v in enumerate(vals):
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        u = units[i] if i < len(units) else (units[0] if units else "MONTH")
        days = v * {"DAY": 1, "WEEK": 7, "MONTH": 30.44, "YEAR": 365.25}.get(str(u).upper(), 30.44)
        if 0 < days < 365.25 * 12:
            out.append(base + pd.Timedelta(days=days))
    return out


def single_bid(x):
    codes, vals = x.get("received-submissions-type-code") or [], x.get("received-submissions-type-val") or []
    t = [float(v) for c, v in zip(codes, vals) if c == "tenders" and str(v).replace(".", "", 1).isdigit()]
    return (np.mean([v == 1 for v in t]) if t else np.nan), (np.mean(t) if t else np.nan)


def norm_country(c):
    """TED API gives ISO3 ('POL'); national pulls and the TED bulk CSV give ISO2 ('PL', 'UK', 'GR')."""
    if not isinstance(c, str):
        return None
    c = c.strip().upper()
    return ISO3.get(c) if len(c) == 3 else {"UK": "GB", "GR": "EL"}.get(c, c) if len(c) == 2 else None


def notice_files():
    """TED API pull, plus national portals only when PANEL_NATIONAL=1.

    Off by default so the README's TED-only results reproduce. When on, only notice-schema sources are read
    (the *_inst_* files are institution activity with another schema). Known limits when on, not yet handled:
      - the same procedure can appear in TED and on a national portal under different numbers (double counts);
      - Italy CIG rows are per lot (about 700k rows), so Italian buyers dominate call counts and targets;
      - French DECP gives a SIRET, not a name, as buyer-name, so French buyers never merge with their TED rows.
    Step 21_silent_buyers_national.py joins national data by official buyer ID and is the cleaner route."""
    files = [(f, "ted") for f in sorted(glob.glob(str(RAW / "ted_med_*.jsonl")))]
    nat = ROOT / "data_raw" / "national"
    if os.environ.get("PANEL_NATIONAL") == "1" and nat.exists():
        for f in jsonl_files(nat / "*.jsonl"):  # plain or .jsonl.gz
            src = pathlib.Path(f).name.split(".")[0].rsplit("_", 1)[0]
            if src in NATIONAL_SOURCES:
                files.append((f, src))
    return files


def load_notices():
    rows = []
    for f, src in notice_files():
        with open_jsonl(f) as fh:
            for line in fh:
                x = json.loads(line)
                if src == "ted_bulk" and (x.get("publication-date") or "") >= TED_API_START:
                    continue  # the TED API pull already covers these
                groups = cpv_groups(x.get("classification-cpv"))
                buyer = norm_name(first(x.get("buyer-name")))
                pub = pd.to_datetime((x.get("publication-date") or "")[:10], errors="coerce")
                if not groups or not buyer or pd.isna(pub):
                    continue
                t = x.get("notice-type") or ""
                kind = ("call" if t.startswith("cn-") else "award" if t.startswith(("can-standard", "can-social"))
                        else "pin" if t.startswith("pin") else "change" if t in ("corr", "can-modif")
                        else "direct" if t == "veat" else "other")
                pop = [p for p in x.get("place-of-performance") or [] if isinstance(p, str) and len(p) >= 4
                       and p[:2].isalpha() and p[:3] not in ISO3]
                nuts2 = pop[0][:4].replace("GR", "EL", 1).replace("UK", "GB", 1) if pop else None
                sb, nb = single_bid(x) if kind == "award" else (np.nan, np.nan)
                rows.append(dict(
                    pub=pub, kind=kind, subtype=x.get("notice-subtype"), groups=groups,
                    source=src, country=norm_country(first(x.get("buyer-country"))), buyer_name=first(x.get("buyer-name")),
                    buyer_norm=buyer, nuts2=nuts2, title=first(x.get("title-proc")),
                    ends=lot_end_dates(x, pub) if kind in ("award", "call") else [],
                    renewals=max([int(r) for r in x.get("renewal-maximum-lot") or [] if str(r).isdigit()] or [np.nan]),
                    framework=any(f not in (None, "none") for f in x.get("framework-agreement-lot") or []),
                    eu_funds=bool(x.get("eu-funds-programme-lot")),
                    winners=x.get("winner-name") or [], winner_ids=x.get("winner-identifier") or [],
                    single_bid=sb, n_bids=nb, value=pd.to_numeric(first(x.get("tender-value")), errors="coerce"),
                    pubno=x.get("publication-number")))
    d = pd.DataFrame(rows).drop_duplicates("pubno")
    # Brexit: UK buyers left TED on 1 Jan 2021, so from then on their pairs look silent and teach the model that
    # UK buyers never call. UK buyers are left out of the whole pipeline (panel, models, incumbents, feeds).
    d = d[d.country != "GB"]
    d["buyer"] = d.country.fillna("XX") + "|" + d.buyer_norm
    # buyer's main region: most common NUTS2 over its notices
    reg = d.dropna(subset=["nuts2"]).groupby("buyer").nuts2.agg(lambda s: s.value_counts().index[0])
    d["buyer_nuts2"] = d.buyer.map(reg)
    return d


def build(d):
    """Vectorised: for each cutoff, group-by over all events published before it (no look-ahead)."""
    e = d[["buyer", "groups", "pub", "kind", "eu_funds", "framework", "single_bid"]].explode("groups")
    e = e.rename(columns={"groups": "cpv4"}).sort_values("pub").reset_index(drop=True)
    e["pair"] = e.buyer + "#" + e.cpv4
    calls = e[e.kind == "call"].drop_duplicates(["pair", "pub"]).copy()
    calls["gap"] = calls.groupby("pair").pub.diff().dt.days / 30.44
    calls.loc[calls.gap <= 1, "gap"] = np.nan  # lots or re-posts of one procedure days apart are not a cycle
    ends = d[d.kind.isin(["award", "call"])][["buyer", "groups", "pub", "ends"]].explode("groups").explode("ends")
    ends = ends.dropna(subset=["ends"]).rename(columns={"groups": "cpv4", "ends": "end"})
    ends["end"] = pd.to_datetime(ends.end, errors="coerce")
    ends = ends.dropna(subset=["end"])
    ends = ends[ends.end <= pd.Timestamp("2100-01-01")]  # drop far-future garbage dates
    ends["pair"] = ends.buyer + "#" + ends.cpv4
    img = d[d.kind.isin(["award", "call"]) & d.groups.apply(lambda g: "3311" in g)][["buyer", "pub"]]
    out = []
    for c in CUTOFFS:
        def mago(s):  # months from s to the cutoff; works on empty results too
            return (c - pd.to_datetime(s)).dt.days / 30.44 if len(s) else pd.Series(dtype=float)
        pre = e[e.pub < c]
        g = pre.groupby("pair")
        f = pd.DataFrame({"last_any": g.pub.max()})
        f = f[mago(f.last_any) <= LOOKBACK_Y * 12]

        def cnt(kind, m0, m1, by="pair", src=pre):
            a = (c - src.pub).dt.days / 30.44
            s = src[(a >= m0) & (a < m1) & ((src.kind == kind) if kind else True)]
            return s.groupby(by).size()
        f["A_calls_1y"] = cnt("call", 0, 12)
        f["A_calls_3y"] = cnt("call", 0, 36)
        f["A_calls_all"] = cnt("call", 0, 999)
        f["A_awards_3y"] = cnt("award", 0, 36)
        for k, (m0, m1) in {2: (18, 30), 3: (30, 42), 4: (42, 54), 5: (54, 66)}.items():
            f[f"A_calls_ann{k}"] = cnt("call", m0, m1)
        f["Bd_pins_12m"] = cnt("pin", 0, 12)
        f["Bd_pins_any"] = cnt("pin", 0, 999)
        f["Bd_changes_12m"] = cnt("change", 0, 12)
        f["Bd_direct_12m"] = cnt("direct", 0, 12)
        f["Bd_direct_any"] = cnt("direct", 0, 999)
        cnt_cols = [k for k in f if k != "last_any"]
        f[cnt_cols] = f[cnt_cols].fillna(0)
        last = lambda kind: pre[pre.kind == kind].groupby("pair").pub.max()
        f["A_months_since_call"] = mago(last("call"))
        f["A_months_since_award"] = mago(last("award"))
        f["A_months_since_any"] = mago(f.last_any)
        f["Bd_months_since_pin"] = mago(last("pin"))
        cg = calls[calls.pub < c].groupby("pair").gap
        f["A_median_gap"] = cg.median()
        f["A_dueness"] = f.A_months_since_call / f.A_median_gap
        f["A_due_in_months"] = f.A_median_gap - f.A_months_since_call
        aw = pre[pre.kind == "award"].groupby("pair")
        f["Bd_single_bid_rate"] = aw.single_bid.mean()
        f["Bd_eu_funds_any"] = g.eu_funds.any().astype(int)
        f["Bd_framework_last"] = g.framework.last().astype(int)
        # contract ends known at the cutoff (eForms notices only, about Nov 2023 on)
        en = ends[ends.pub < c]
        f["A_contract_ends_known"] = en.groupby("pair").size()
        en = en[en.end >= c - pd.Timedelta(days=90)]
        f["A_months_to_contract_end"] = -mago(en.groupby("pair").end.min())
        f["A_contract_ends_next12"] = en[en.end < c + pd.Timedelta(days=365)].groupby("pair").size()
        f[["A_contract_ends_known", "A_contract_ends_next12"]] = f[["A_contract_ends_known", "A_contract_ends_next12"]].fillna(0)
        # targets
        fut = (calls.pub - c).dt.days
        f["y6"] = f.index.isin(calls.pair[(fut >= 0) & (fut < 182)]).astype(int)
        f["y12"] = f.index.isin(calls.pair[(fut >= 0) & (fut < 365)]).astype(int)
        # buyer-level context
        f["buyer"] = f.index.str.split("#").str[0]
        f["cpv4"] = f.index.str.split("#").str[1]
        bpre = pre.drop_duplicates(["buyer", "pub", "kind"])
        f["A_buyer_calls_12m"] = f.buyer.map(cnt("call", 0, 12, "buyer", bpre)).fillna(0)
        f["Bd_buyer_pins_12m"] = f.buyer.map(cnt("pin", 0, 12, "buyer", bpre)).fillna(0)
        f["A_buyer_groups_active"] = f.groupby("buyer").cpv4.transform("size")
        ia = (c - img.pub).dt.days / 30.44
        f["A_imaging_7_10y"] = f.buyer.map(img[(ia >= 84) & (ia < 120)].groupby("buyer").size()).fillna(0)
        f["cutoff"] = c
        out.append(f.drop(columns="last_any").reset_index(names="pair"))
        print(c.date(), len(f), round(f.y12.mean(), 3), flush=True)
    p = pd.concat(out, ignore_index=True)
    info = d.groupby("buyer").agg(country=("country", "first"), buyer_nuts2=("buyer_nuts2", "first"),
                                  buyer_name=("buyer_name", lambda s: s.value_counts().index[0]))
    p = p.join(info, on="buyer")
    p["A_country"] = p.country.fillna("XX")
    p["A_quarter"] = p.cutoff.dt.quarter
    return p


def add_regional_B(p):
    """Join iteration 1's regional B features (already taken as of t-2) by the buyer's NUTS2 and the cutoff year."""
    rp = pd.read_parquet(DATA / "panel_region_year.parquet")
    rel = pd.read_csv(ROOT / "results" / "B_feature_relevance.csv")
    fam = ("units_", "exams_", "gdp_p", "unemployment", "gov_balance", "gov_debt", "inflation")
    drop = ("spend", "health_exp", "capex", "wb_health")  # spending family: no gain in iteration 1
    keep = [f for f in rel.feature if any(k in f for k in fam) and not any(k in f for k in drop)][:15]
    keep += [f for f in rp if f.startswith("B_cohesion")]  # EU cohesion health money, all columns
    keep = list(dict.fromkeys(k for k in keep if k in rp))
    r = rp[["nuts2", "year", "calls_med", "A_calls_lag1", "A_calls_trend"] + keep].rename(
        columns={"nuts2": "buyer_nuts2", "A_calls_lag1": "Br_region_calls_lag1", "A_calls_trend": "Br_region_calls_trend",
                 **{k: "Br_" + k[2:] for k in keep}}).drop(columns="calls_med")
    p["year"] = p.cutoff.dt.year
    return p.merge(r, on=["buyer_nuts2", "year"], how="left")


if __name__ == "__main__":
    d = load_notices()
    print("notices", len(d), d.kind.value_counts().to_dict(), d.source.value_counts().to_dict())
    keep = ["pubno", "pub", "kind", "subtype", "source", "country", "buyer", "buyer_name", "buyer_nuts2", "groups", "title",
            "renewals", "framework", "eu_funds", "winners", "winner_ids", "single_bid", "n_bids", "value"]
    d2 = d[keep].copy()
    d2["ends"] = d.ends.apply(lambda l: [str(x.date()) for x in l])
    d2["winner_ids"] = d2["winner_ids"].apply(lambda l: [str(x) for x in l] if isinstance(l, list) else [])
    d2["winners"] = d2["winners"].apply(lambda l: [str(x) for x in l] if isinstance(l, list) else [])
    d2.to_parquet(DATA / "ted_buyer_notices.parquet")
    p = add_regional_B(build(d))
    p.to_parquet(DATA / "panel_buyer_cpv_quarter.parquet")
    print("panel", p.shape, "pairs", p[["buyer", "cpv4"]].drop_duplicates().shape[0], "buyers", p.buyer.nunique())
    print(p.groupby(p.cutoff.dt.year)[["y6", "y12"]].mean().round(3).to_string())
