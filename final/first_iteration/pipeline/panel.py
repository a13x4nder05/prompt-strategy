"""Build the buyer panel and its feature families: TED notices (A, Bd, Br), institution notices (I), national-only tenders, national history, COCIR and RRF (N, C, R).

Stages (run with `python run.py <stage>`): build_panel, build_institution_features, build_national_tenders, build_new_signal_features,
build_hannes_signal_features.
"""
import bisect, glob, gzip, json, pathlib, re, unicodedata
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from . import call_model


# ----------------------------------------------------------------------------------------------------
# build_panel  (was code/07_build_buyer_panel.py)
# ----------------------------------------------------------------------------------------------------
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


def load_notices():
    rows = []
    for f in sorted(glob.glob(str(RAW / "ted_med_*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                x = json.loads(line)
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
                    country=ISO3.get(first(x.get("buyer-country"))), buyer_name=first(x.get("buyer-name")),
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
    d = mark_eforms_versions(d)
    # buyer's main region: most common NUTS2 over its notices
    reg = d.dropna(subset=["nuts2"]).groupby("buyer").nuts2.agg(lambda s: s.value_counts().index[0])
    d["buyer_nuts2"] = d.buyer.map(reg)
    return d


VERSION_DAYS = 90


def mark_eforms_versions(d):
    """eForms (TED from about Nov 2023) publishes a corrigendum as a new version under the ORIGINAL notice type, so
    a corrected contract notice looks like a second call (legacy TED had a separate 'corr' type). The first-iteration
    review found 32-39% of 2024-26 'calls' repeat a call by the same buyer with the same title, at a median of
    17 days; without them, calls per year are flat (about 18-20k) instead of doubling. Here:
      - a call with the same buyer and normalised title as a call in the 90 days before it is a version: kind
        'change', is_version True
      - an award likewise, but only if its winners are among the earlier notice's winners (separate lot awards of
        one procedure, with other winners, stay awards)
    Pre-eForms notices carry no title in our pull, so they are untouched (they were never affected).
    The exact fix is TED's procedure identifier and notice version, which our pull did not keep (open question)."""
    t = d.title.fillna("").str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    d = d.assign(_t=t, is_version=False)
    for kind in ("call", "award"):
        m = (d.kind == kind) & (d._t.str.len() > 5)
        x = d[m].sort_values("pub")
        g = x.groupby(["buyer", "_t"])
        gap = (x.pub - g.pub.shift()).dt.days
        v = gap <= VERSION_DAYS
        if kind == "award":
            prev = g.winners.shift()
            as_set = lambda w: set(w) if w is not None and not isinstance(w, float) else None
            v &= np.array([(a is not None and b is not None and a <= b) for a, b in zip(x.winners.map(as_set), prev.map(as_set))])
        d.loc[v[v].index, "is_version"] = True
    d.loc[d.is_version, "kind"] = "change"
    return d.drop(columns="_t")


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
    ends["end"] = pd.to_datetime(ends.end)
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
        # seasonality (month of year), relative to the cutoff's month so it also works for the December feed
        # cutoff, which no training cutoff has: rel = calendar months from the cutoff's month to the call's month
        pc = calls[calls.pub < c]
        rel = (pc.pub.dt.month - c.month) % 12
        gp = rel.groupby(pc.pair)
        f["A_season_share_next3m"] = (rel < 3).groupby(pc.pair).mean()
        f["A_season_share_next6m"] = (rel < 6).groupby(pc.pair).mean()
        f["A_season_months_to_usual"] = gp.agg(lambda r: r.value_counts().index[0])
        f["A_month"] = c.month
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
        bc = pre[pre.kind == "call"].drop_duplicates(["buyer", "pub"])
        brel = (bc.pub.dt.month - c.month) % 12
        f["A_buyer_season_share_next3m"] = f.buyer.map((brel < 3).groupby(bc.buyer).mean())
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


def build_panel():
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
variants of one buyer stay split; the 'buyer-identifier' field could merge them for 2024+).

    Former code/07_build_buyer_panel.py."""
    d = load_notices()
    print("notices", len(d), d.kind.value_counts().to_dict())
    keep = ["pubno", "pub", "kind", "subtype", "country", "buyer", "buyer_name", "buyer_nuts2", "groups", "title",
            "renewals", "framework", "eu_funds", "winners", "winner_ids", "single_bid", "n_bids", "value", "is_version"]
    d2 = d[keep].copy()
    d2["ends"] = d.ends.apply(lambda l: [str(x.date()) for x in l])
    d2.to_parquet(DATA / "ted_buyer_notices.parquet")
    p = add_regional_B(build(d))
    p.to_parquet(DATA / "panel_buyer_cpv_quarter.parquet")
    print("panel", p.shape, "pairs", p[["buyer", "cpv4"]].drop_duplicates().shape[0], "buyers", p.buyer.nunique())
    print(p.groupby(p.cutoff.dt.year)[["y6", "y12"]].mean().round(3).to_string())


# ----------------------------------------------------------------------------------------------------
# build_institution_features  (was code/12_institution_features.py)
# ----------------------------------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = pathlib.Path(__file__).resolve().parent


def load_inst():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data_raw" / "ted_inst" / "ted_inst_*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                x = json.loads(line)
                name = norm_name(first(x.get("buyer-name")))
                pub = pd.to_datetime((x.get("publication-date") or "")[:10], errors="coerce")
                if not name or pd.isna(pub):
                    continue
                cpv = x.get("classification-cpv") or []
                t = x.get("notice-type") or ""
                ends = [pd.to_datetime(e[:10], errors="coerce") for e in x.get("contract-duration-end-date-lot") or []]
                rows.append(dict(
                    pubno=x.get("publication-number"), pub=pub,
                    buyer=(ISO3.get(first(x.get("buyer-country"))) or "XX") + "|" + name,
                    kind="call" if t.startswith("cn-") else "award" if t.startswith(("can-standard", "can-social")) else "other",
                    build=any(c.startswith("45215") for c in cpv), maint=any(c.startswith("50421") for c in cpv),
                    it=any(c.startswith("48814") for c in cpv),
                    end=min([e for e in ends if pd.notna(e)], default=pd.NaT),
                    eu=bool(x.get("eu-funds-programme-lot")),
                    legal=first(x.get("buyer-legal-type")), activity=first(x.get("main-activity"))))
    return pd.DataFrame(rows).drop_duplicates("pubno")


def features(p, d):
    d = d[d.buyer.isin(set(p.buyer))]
    out = []
    for c in sorted(p.cutoff.unique()):
        c = pd.Timestamp(c)
        pre = d[d.pub < c]
        age = (c - pre.pub).dt.days / 30.44
        f = pd.DataFrame(index=pd.Index(p.loc[p.cutoff == c, "buyer"].unique(), name="buyer"))

        def cnt(mask, months):
            return pre[mask & (age < months)].groupby("buyer").size()

        def since(mask):
            last = pre[mask].groupby("buyer").pub.max()
            return (c - last).dt.days / 30.44 if len(last) else pd.Series(dtype=float)
        for fam in ("build", "maint", "it"):
            m = pre[fam]
            win = 36 if fam == "build" else 24
            f[f"I_{fam}_calls"] = cnt(m & (pre.kind == "call"), win)
            f[f"I_{fam}_awards"] = cnt(m & (pre.kind == "award"), win)
            f[f"I_{fam}_months_since"] = since(m)
        e = pre[pre.maint & pre.end.notna()]
        f["I_maint_ends_next12"] = e[(e.end >= c) & (e.end < c + pd.Timedelta(days=365))].groupby("buyer").size()
        f["I_eu_funds"] = pre[pre.eu & (age < 36)].groupby("buyer").size()
        cnt_cols = [k for k in f if not k.endswith("months_since")]
        f[cnt_cols] = f[cnt_cols].fillna(0)
        f["cutoff"] = c
        out.append(f.reset_index())
    f = pd.concat(out, ignore_index=True)
    mode = lambda s: s.dropna().value_counts().index[0] if s.notna().any() else None
    meta = d.groupby("buyer").agg(I_legal=("legal", mode), I_activity=("activity", mode))
    return f.join(meta, on="buyer")


def build_institution_features():
    """Quiet-pairs study, step 12: institution-level features for each buyer and cutoff (family prefix I_).

From step 10's TED pull of what hospitals buy besides medtech, matched to the panel's buyers by the same
country + normalised name key as step 7. Only notices published before the cutoff count.
  I_build_*   construction of health facilities (45215*): calls and awards in 3 years, months since the last
  I_maint_*   repair and maintenance of medical equipment (50421*): calls and awards in 2 years, months since,
              maintenance contracts ending in the next 12 months (eForms only)
  I_it_*      medical information systems (48814*): calls in 2 years, months since
  I_eu_funds  any of these notices in 3 years flagged with an EU funds programme (eForms only)
  I_type      buyer type read from its name (step 11's keywords), and I_legal / I_activity: TED's own
              buyer-legal-type and main-activity, the buyer's most common value in these notices
Output: data/panel_institution.parquet (panel keys + I_ columns).

    Former code/12_institution_features.py."""
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet",
                        columns=["pair", "buyer", "cpv4", "cutoff", "buyer_name"])
    d = load_inst()
    print("institution notices", len(d), "matched to panel buyers", round(d.buyer.isin(set(p.buyer)).mean(), 3),
          "panel buyers with any", round(pd.Series(p.buyer.unique()).isin(set(d.buyer)).mean(), 3))
    f = features(p, d)
    types = p.drop_duplicates("buyer").set_index("buyer").buyer_name.apply(call_model.buyer_type).rename("I_type")
    out = p[["pair", "buyer", "cutoff"]].merge(f, on=["buyer", "cutoff"], how="left").join(types, on="buyer")
    out.to_parquet(ROOT / "data" / "panel_institution.parquet")
    print(out.drop(columns=["pair", "buyer", "cutoff"]).describe(include="all").T.iloc[:, :4].to_string())


# ----------------------------------------------------------------------------------------------------
# build_national_tenders  (was code/20_build_national_tenders.py)
# ----------------------------------------------------------------------------------------------------
def build_national_tenders():
    """Step 20: find the national-only medtech tenders, the ones TED never shows.

Input: OpenTender medtech records (step 16) and our TED medtech notices (step 7, UK left out).
A record counts as national-only when OpenTender did not take it from TED (no TED link, no TED notice id:
source "national" or "none") and either
  1. its value is below the EU threshold of that year (no duty to publish on TED; only 2% of the records
     OpenTender took from TED are below it), or
  2. it is above the threshold or has no value, and our TED pull has no notice from the same buyer, in the
     same country, for a shared CPV group, within 45 days of it (any kind: PIN, call, award, VEAT).
Buyer names are matched by exact normalised name or, because portals spell names differently ("Azienda USL
Toscana Centro" vs "AZIENDA UNITA' SANITARIA LOCALE TOSCANA CENTRO"), by a token-set similarity of 90 or
more within the country.
Why not the matcher alone: it finds 96% of the records OpenTender took from TED (recall), but it also
"finds" a TED notice for 46% of below-threshold national records, which are almost never on TED. Big
hospitals publish on TED every few weeks, so buyer + CPV group + date cannot tell two tenders apart, and
TED has no titles before eForms (late 2023) and few values to compare. So rule 2 is conservative: it may
count some national-only tenders above the threshold as being on TED.

Each record also gets
  proc_class   open_call (publicly advertised: open, restricted, simplified, French MAPA, ...),
               invited (negotiated with invited suppliers, no public notice), calloff (order under a
               framework or central purchasing agreement), direct (direct award, negotiated without
               publication), unknown
  below_threshold  value under the EU sub-central supplies threshold of that year (no TED duty)
Scope: 2017 to 2024 (the TED pull starts Nov 2016 and OpenTender ends Dec 2024), same medtech scope as
step 6, UK out. Coverage differs a lot by country, see results/national/coverage_by_country.csv:
national portals are in OpenTender for IT, PT, PL (to 2020), RO, CZ, FR, HR, BG, SI, AT, HU, IE, SK, EE,
CH, ES; the Nordics, DE, BE, GR, LV and others are TED only, so national-only tenders there stay unseen.
Output: data/opentender_medtech.parquet (all records, with flags), data/national_tenders.parquet
(national-only), results/national/*.csv

    Former code/20_build_national_tenders.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = ROOT / "results" / "national"
    RES.mkdir(parents=True, exist_ok=True)

    WINDOW = 45    # days either side
    SIM = 90       # token-set similarity for buyer names
    # EU thresholds for supplies and services, sub-central buyers (most hospitals), EUR
    THRESHOLD = {2016: 209_000, 2017: 209_000, 2018: 221_000, 2019: 221_000, 2020: 214_000, 2021: 214_000,
                 2022: 215_000, 2023: 215_000, 2024: 221_000}

    DIRECT = re.compile(r"affidamento diretto|senza previa|negociere fara|sans_pub|without_call|without_pub|"
                        r"bez zve|neg-wo-call|ajuste direto|^wr$|^3$|adjudicaci[oó]n directa|z wolnej|"
                        r"direct award|negotiated without", re.I)
    CALLOFF = re.compile(r"accordo quadro|convenzione|acordo.quadro|framework|^7$|^12$|ugovor|rámcov", re.I)
    INVITED = re.compile(r"negoziata|cottimo|economia|invit", re.I)
    OPEN = re.compile(r"aperta|ristretta|concurso|licitatie|procedura simplificata|cerere de oferta|ouvert|"
                      r"restreint|procedure_adapte|adapt|pt_open|pt_restricted|pt_simplified|otev|zjednodu|^pn$|"
                      r"^po$|^le$|^1$|^2$|^9$|abierto|^open$|restricted|competitive|dialog", re.I)


    def proc_class(method, details):
        d = details.strip() if isinstance(details, str) else ""
        if CALLOFF.search(d):
            return "calloff"
        if DIRECT.search(d) and not re.search(r"concurso p[uú]blico", d, re.I):
            return "direct"
        if INVITED.search(d):
            return "invited"
        if OPEN.search(d):
            return "open_call"
        return {"open": "open_call", "selective": "open_call", "limited": "invited", "direct": "direct"}.get(method,
                                                                                                             "unknown")


    def load_opentender():
        rows = []
        for f in sorted(glob.glob(str(ROOT / "data_raw" / "opentender" / "*.jsonl.gz"))):
            cc = pathlib.Path(f).name[:2]
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    r = json.loads(line)
                    groups = cpv_groups(r["cpvs"])
                    dates = [d for d in r["doc_pub_dates"] if d] or [r["date"]]
                    rows.append(dict(
                        ocid=r["ocid"], country=cc, date=pd.to_datetime(min(dates), errors="coerce"),
                        source=r["source"], tender_id=r["tender_id"], title=r["title"], groups=groups,
                        buyer_name=r["buyer_name"], buyer_norm=norm_name(r["buyer_name"]),
                        region=(r["buyer_addr"] or {}).get("region"), value=r["value"], currency=r["currency"],
                        method=r["method"], method_details=r["method_details"], n_bids=r["n_bids"] or np.nan,
                        n_awards=len(r["awards"]),
                        suppliers=sorted({s for a in r["awards"] for s in a["suppliers"] if s})))
        d = pd.DataFrame(rows).drop_duplicates("ocid")
        d = d[d.date.between("2017-01-01", "2024-12-31") & d.groups.map(len).gt(0) & d.buyer_norm.notna()].copy()
        d["year"] = d.date.dt.year
        d["country"] = d.country.replace({"GR": "EL"})   # TED and the panel use EL for Greece
        d["buyer"] = d.country + "|" + d.buyer_norm
        d["proc_class"] = [proc_class(m, x) for m, x in zip(d.method, d.method_details)]
        eur = d.currency.isna() | d.currency.eq("EUR")
        d["below_threshold"] = np.where(eur & d.value.notna(), d.value < d.year.map(THRESHOLD), np.nan)
        return d


    def buyer_map(ot, ted):
        """OpenTender buyer key -> TED buyer keys with the same or a similar name, within the country."""
        out = {}
        for cc, g in ot.groupby("country"):
            tb = ted.loc[ted.country == cc, ["buyer", "buyer_norm"]].drop_duplicates("buyer")
            tnames = tb.buyer_norm.tolist()
            tkeys = tb.buyer.tolist()
            exact = dict(zip(tnames, tkeys))
            names = g.buyer_norm.drop_duplicates().tolist()
            if not tnames:
                continue
            hits = process.cdist(names, tnames, scorer=fuzz.token_set_ratio, score_cutoff=SIM, workers=-1)
            for i, n in enumerate(names):
                js = np.nonzero(hits[i])[0]
                keys = {tkeys[j] for j in js}
                if n in exact:
                    keys.add(exact[n])
                if keys:
                    out[f"{cc}|{n}"] = keys
        return out


    def main():
        ot = load_opentender()
        ted = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet",
                              columns=["pub", "kind", "country", "buyer", "groups"])
        ted["buyer_norm"] = ted.buyer.str.split("|", n=1).str[1]
        print(f"OpenTender medtech records 2017-24: {len(ot):,}; TED notices: {len(ted):,}")

        idx = {}   # (TED buyer, group) -> sorted publication days
        for b, gs, p in zip(ted.buyer, ted.groups, ted.pub.values.astype("datetime64[D]").astype(np.int64)):
            for g in gs:
                idx.setdefault((b, g), []).append(p)
        for v in idx.values():
            v.sort()
        bmap = buyer_map(ot, ted)
        days = ot.date.values.astype("datetime64[D]").astype(np.int64)
        match = np.zeros(len(ot), bool)
        for i, (b, gs, t) in enumerate(zip(ot.buyer, ot.groups, days)):
            for tb in bmap.get(b, ()):
                for g in gs:
                    v = idx.get((tb, g))
                    if v and bisect.bisect_right(v, t + WINDOW) > bisect.bisect_left(v, t - WINDOW):
                        match[i] = True
                        break
                if match[i]:
                    break
        ot["ted_match"] = match
        ot["buyer_on_ted"] = ot.buyer.isin(bmap.keys())
        ot["national_only"] = ot.source.ne("ted") & (ot.below_threshold.eq(1) | ~ot.ted_match)
        ot.to_parquet(ROOT / "data" / "opentender_medtech.parquet", index=False)
        nat = ot[ot.national_only]
        nat.to_parquet(ROOT / "data" / "national_tenders.parquet", index=False)

        # matcher check on records OpenTender took from TED
        t = ot[ot.source.eq("ted")]
        recall = t.groupby("country").ted_match.mean().rename("matcher_recall_on_ted_records")
        cov = ot.groupby("country").agg(records=("ocid", "size"), from_ted=("source", lambda s: (s == "ted").sum()),
                                        national_source=("source", lambda s: (s == "national").sum()),
                                        no_link=("source", lambda s: (s == "none").sum()),
                                        national_only=("national_only", "sum"),
                                        first_year_national=("year", lambda s: s[ot.loc[s.index, "source"].ne("ted")].min()),
                                        last_year_national=("year", lambda s: s[ot.loc[s.index, "source"].ne("ted")].max()))
        cov = cov.join(recall).sort_values("national_only", ascending=False)
        cov.to_csv(RES / "coverage_by_country.csv")
        by = nat.groupby(["country", "year", "proc_class"]).size().unstack("proc_class", fill_value=0)
        by.to_csv(RES / "national_only_by_country_year_class.csv")
        grp = nat.explode("groups").groupby(["country", "groups"]).size().unstack("groups", fill_value=0)
        grp.to_csv(RES / "national_only_by_country_cpv_group.csv")
        buyers = (nat.groupby("buyer").agg(country=("country", "first"), buyer_name=("buyer_name", "first"),
                                           national_only=("ocid", "size"),
                                           open_calls=("proc_class", lambda s: (s == "open_call").sum()),
                                           below_threshold=("below_threshold", lambda s: (s == 1).sum()),
                                           on_ted=("buyer_on_ted", "first"))
                  .sort_values("national_only", ascending=False))
        buyers.to_csv(RES / "national_only_buyers.csv")

        print(cov.to_string())
        print("\nnational-only by procedure class:\n", nat.proc_class.value_counts().to_string())
        print("\nnational-only with a value: below the EU threshold",
              f"{(nat.below_threshold == 1).sum():,} of {nat.below_threshold.notna().sum():,}")
        print(f"buyers with national-only tenders: {nat.buyer.nunique():,}, of which never seen on TED: "
              f"{(~buyers.on_ted).sum():,}")
        print(f"matcher recall on TED-sourced records (all countries): {t.ted_match.mean():.3f}")
        low = ot[ot.source.ne("ted") & ot.below_threshold.eq(1)]
        print(f"matcher 'finds' TED for below-threshold national records (false matches): {low.ted_match.mean():.3f}")


    main()


# ----------------------------------------------------------------------------------------------------
# build_new_signal_features  (was code/21_new_signal_features.py)
# ----------------------------------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = pathlib.Path(__file__).resolve().parent
LAG, WIN = 24, 36   # months
COVER_MIN = 50      # national-only records a country needs in a year to count as covered
RRF_START, RRF_END = pd.Timestamp("2021-07-01"), pd.Timestamp("2026-08-31")
AVAIL = {(2021, 2015): "2016-12-01", (2021, 2018): "2019-12-01", (2021, 2020): "2021-10-01",
         (2023, 2022): "2023-11-21", (2026, 2025): "2026-11-24"}
COUNTRY_NAMES = {"Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Cyprus": "CY",
                 "Czechia": "CZ", "Czech Republic": "CZ", "Denmark": "DK", "Estonia": "EE", "Finland": "FI",
                 "France": "FR", "Germany": "DE", "Greece": "EL", "Hungary": "HU", "Ireland": "IE", "Italy": "IT",
                 "Latvia": "LV", "Lithuania": "LT", "Luxembourg": "LU", "Malta": "MT", "Netherlands": "NL",
                 "Poland": "PL", "Portugal": "PT", "Romania": "RO", "Slovakia": "SK", "Slovenia": "SI",
                 "Spain": "ES", "Sweden": "SE"}


def months(a, b):
    return (a - b).dt.days / 30.44


def best_match(ot, ted):
    """OpenTender buyer -> the one most similar TED buyer in the same country (exact name, else token-sort
    similarity >= 90). Step 20's matcher allows several TED buyers per name, which is right for "is this on
    TED?" but would copy one hospital's history onto many buyers here."""
    out = {}
    for cc, g in ot.drop_duplicates("buyer").groupby("country"):
        tb = ted[ted.country == cc]
        if tb.empty:
            continue
        tnames, tkeys = tb.buyer_norm.tolist(), tb.buyer.tolist()
        exact = dict(zip(tnames, tkeys))
        names = g.buyer_norm.tolist()
        sim = process.cdist(names, tnames, scorer=fuzz.token_sort_ratio, workers=-1)
        best = sim.argmax(axis=1)
        for i, (n, b) in enumerate(zip(names, g.buyer)):
            if n in exact:
                out[b] = exact[n]
            elif sim[i, best[i]] >= 90:
                out[b] = tkeys[best[i]]
    return out


def national(p, lag=LAG, prefix="N_"):
    ot = pd.read_parquet(ROOT / "data" / "opentender_medtech.parquet")
    ted = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet", columns=["country", "buyer"])
    ted = ted.drop_duplicates("buyer")
    ted["buyer_norm"] = ted.buyer.str.split("|", n=1).str[1]
    # coverage: country-years with at least COVER_MIN national-only records
    nat = ot[ot.national_only].groupby(["country", "year"]).size()
    covered = set(nat[nat >= COVER_MIN].index)
    bmap = best_match(ot[ot.national_only], ted)
    n = ot[ot.national_only].copy()
    n["tb"] = n.buyer.map(bmap)
    n = n.dropna(subset=["tb"]).explode("groups").rename(columns={"groups": "cpv4"})
    n = n[["tb", "cpv4", "date", "proc_class"]]
    print(f"national-only records linked to panel buyers: {len(n):,} rows, {n.tb.nunique():,} buyers")
    out = []
    for c in sorted(p.cutoff.unique()):
        c = pd.Timestamp(c)
        hi, lo = c - pd.DateOffset(months=lag), c - pd.DateOffset(months=lag + WIN)
        pre = n[n.date < hi]
        win = pre[pre.date >= lo]
        g = win.groupby(["tb", "cpv4"])
        f = pd.DataFrame({"N_calls_3y": win[win.proc_class.isin(["open_call", "invited"])].groupby(["tb", "cpv4"]).size(),
                          "N_all_3y": g.size(),
                          "N_direct_3y": win[win.proc_class.isin(["direct", "calloff"])].groupby(["tb", "cpv4"]).size()})
        last = pre.groupby(["tb", "cpv4"]).date.max()
        f["N_months_since"] = months(pd.Series(c, index=last.index), last)
        f = f.reset_index().rename(columns={"tb": "buyer"})
        f["N_buyer_all_3y"] = f.buyer.map(win.groupby("tb").size())
        f["cutoff"] = c
        yrs = range(lo.year, hi.year + (hi.month > 1))
        cov = {cc for cc in p.country.dropna().unique() if all((cc, y) in covered for y in yrs)}
        out.append((f, c, cov))
    rows = []
    for f, c, cov in out:
        q = p.loc[p.cutoff == c, ["pair", "buyer", "cpv4", "country", "cutoff"]]
        q = q.merge(f.drop(columns="cutoff"), on=["buyer", "cpv4"], how="left")
        q["N_buyer_all_3y"] = q.N_buyer_all_3y.astype(float).fillna(q.buyer.map(f.groupby("buyer").N_buyer_all_3y.first()))
        q["N_covered"] = q.country.isin(cov).astype(float)
        cnt = ["N_calls_3y", "N_all_3y", "N_direct_3y", "N_buyer_all_3y"]
        q[cnt] = q[cnt].fillna(0)
        q.loc[q.N_covered == 0, cnt + ["N_months_since"]] = np.nan
        rows.append(q.drop(columns=["buyer", "cpv4", "country"]))
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns=lambda k: prefix + k[2:] if k.startswith("N_") else k)


def cocir(p):
    a = pd.read_parquet(ROOT / "data" / "cocir_age_profile.parquet")
    a = a[a.modality.isin(["CT", "MRI", "PET"]) & a.year.isin([y for _, y in AVAIL])].copy()
    a["avail"] = pd.to_datetime([AVAIL.get((e, y)) for e, y in zip(a.edition, a.year)])
    a = a.dropna(subset=["avail"])
    a["country"] = a.country.str.replace("GR", "EL")
    a["country"] = a.country.str.split("+")
    a = a.explode("country")
    a = a.sort_values("avail")
    a["old_chg"] = a.groupby(["country", "modality"]).share_10p.diff()
    rows = []
    for c in sorted(p.cutoff.unique()):
        c = pd.Timestamp(c)
        k = a[a.avail < c].groupby(["country", "modality"]).tail(1).set_index(["country", "modality"])
        w = k[["share_10p", "share_6_10", "old_chg"]].unstack("modality")
        w.columns = [f"C_{m.lower()}_{v}" for v, m in w.columns]
        w["cutoff"] = c
        rows.append(w.reset_index())
    w = pd.concat(rows, ignore_index=True).rename(columns=lambda s: s.replace("share_10p", "old").replace(
        "share_6_10", "mid").replace("old_chg", "old_chg"))
    keep = ["country", "cutoff", "C_ct_old", "C_mri_old", "C_pet_old", "C_ct_mid", "C_mri_mid", "C_ct_old_chg",
            "C_mri_old_chg"]
    w = w[[k for k in keep if k in w]]
    q = p[["pair", "cutoff", "country", "cpv4"]].merge(w, on=["country", "cutoff"], how="left")
    q.loc[q.cpv4 != "3311", [k for k in w if k.startswith("C_")]] = np.nan
    return q.drop(columns=["country", "cpv4"])


EQUIP = r"(?i)equip|device|imaging|diagnos|tomograph|\bmri\b|mammogra|radiother|linac|surg|robot|scanner|hospital"


def rrf(p):
    """Health care projects on the RRF showcase per country, while the RRF runs. Counts only: the EU
    contribution on most pages is the whole measure's budget (EUR 7.9 bn on one Italian training course),
    so amounts are not used. The showcase is a selection of projects, not the full list."""
    f = ROOT / "data" / "rrf_health_projects.parquet"
    if not f.exists():
        print("RRF projects not pulled yet (step 18): R_ columns left out")
        return None
    r = pd.read_parquet(f)
    r = r[r.care]
    r["equipment"] = r.title.str.cat(r.summary, sep=" ").str.contains(EQUIP)
    r["cc"] = r.country.map(lambda s: [COUNTRY_NAMES[x.strip()] for x in str(s).split(",") if x.strip() in COUNTRY_NAMES])
    r = r.explode("cc").dropna(subset=["cc"])
    by = r.groupby("cc").agg(R_care_projects=("url", "size"), R_equipment_projects=("equipment", "sum"))
    print(by.sort_values("R_care_projects", ascending=False).head(10).to_string())
    q = p[["pair", "cutoff", "country"]].join(by, on="country")
    active = q.cutoff.between(RRF_START, RRF_END)
    for k in by.columns:
        q[k] = np.where(active, q[k].fillna(0), 0.0)
    return q.drop(columns="country")


def build_new_signal_features():
    """Step 21: features from the new sources (steps 16-20) for each panel row (buyer x CPV group x cutoff).

Three families, each built so that a cutoff only sees what was known before it:

N_  national-only tender history (OpenTender, step 20), with a 24-month lag.
    OpenTender ends in Dec 2024, so at the 2027 feed cutoff (2026-12-01) its newest record is two years
    old. Training uses the same gap: at cutoff c only records dated before c - 24 months count, in the
    3 years before that (window [c - 60 months, c - 24 months)). The model then learns from history as
    stale as it will be in use, and the 2025 test stays honest.
      N_calls_3y       national-only open or invited calls by the buyer in the group
      N_all_3y         all national-only records (incl. direct awards and framework call-offs) in the group
      N_direct_3y      direct awards and call-offs in the group
      N_buyer_all_3y   all national-only records of the buyer, any medtech group
      N_months_since   months from the buyer's last national-only record in the group to the cutoff
      N_covered        1 if the country has 50+ national-only records in every year of the window
    Each OpenTender buyer is linked to the one most similar panel (TED) buyer in its country (exact
    normalised name, else token-sort similarity >= 90); buyers with no such match are not used. Where the window is not covered, the N_ columns other than N_covered are left empty, so
    "no data" is not read as "no national tenders".

NF_ the same with a 12-month lag, as a sensitivity check only: how much would fresher national data be
    worth? It cannot be used for the 2027 feed, where OpenTender's data is 24 months old.

C_  COCIR equipment age (step 19), country level, imaging rows only (CPV group 3311).
      C_ct_old, C_mri_old, C_pet_old   share of installed units over 10 years old
      C_ct_mid, C_mri_mid              share aged 6-10 years (the next replacement wave)
      C_ct_old_chg, C_mri_old_chg      change in the over-10 share since the previous data point
    Each value counts from its publication date: end-2015 data from Dec 2016, end-2018 from Dec 2019
    (2019 edition), end-2020 from Oct 2021, end-2022 from Nov 2023, end-2025 from 24 Nov 2026.
    "EE+LV+LT" applies to all three Baltic states, "BE+LU" and "IT+MT" to both countries.
    Linacs (radiotherapy edition, Sept 2025) are left out: no training cutoff could see them.

R_  RRF health funding (step 18), country level.
      R_care_projects        health care projects on the Commission's showcase (step 18's care flag)
      R_equipment_projects   those about equipment, imaging, surgery or hospitals
                             both while the RRF runs (Jul 2021 to Aug 2026), 0 before and after. EU amounts
                             are not used: most pages show the whole measure's budget, not the project's.
    The showcase lists examples, not every funded project, so this measures visibility of health
    spending, not its total (guess: proportional enough to rank countries).

Output: data/panel_new_signals.parquet (pair, cutoff + N_, C_, R_ columns).

    Former code/21_new_signal_features.py."""
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet",
                        columns=["pair", "buyer", "cpv4", "cutoff", "country"])
    out = (national(p).merge(national(p, lag=12, prefix="NF_"), on=["pair", "cutoff"], how="left")
           .merge(cocir(p), on=["pair", "cutoff"], how="left"))
    r = rrf(p)
    if r is not None:
        out = out.merge(r, on=["pair", "cutoff"], how="left")
    out.to_parquet(ROOT / "data" / "panel_new_signals.parquet", index=False)
    d = out.drop(columns=["pair", "cutoff"])
    print(pd.DataFrame({"filled": d.notna().mean(), "mean": d.mean(), "nonzero": (d.fillna(0) != 0).mean()}).round(3).to_string())
    m = out.merge(p[["pair", "cutoff", "country"]], on=["pair", "cutoff"])
    print("N_covered share by country (2024 cutoffs):")
    print(m[m.cutoff.dt.year == 2024].groupby("country").N_covered.mean().loc[lambda s: s > 0].round(2).to_string())


# ----------------------------------------------------------------------------------------------------
# build_hannes_signal_features  (new: Hannes's Predikt signals, training-data/, on this panel)
# ----------------------------------------------------------------------------------------------------
# National elections after ParlGov's last update (its development CSV ends in 2022-23 for most countries).
# Parliamentary elections, first round; FR and CY also their presidential elections (the national executive).
ELECTIONS_EXTRA = {
    "FR": ["2017-04-23", "2022-04-10", "2024-06-30"], "CY": ["2018-01-28", "2023-02-05"],
    "ES": ["2023-07-23"], "LU": ["2023-10-08"], "CH": ["2023-10-22"], "PL": ["2023-10-15"], "SK": ["2023-09-30"],
    "NL": ["2023-11-22", "2025-10-29"], "MT": ["2022-03-26"], "PT": ["2024-03-10", "2025-05-18"],
    "HR": ["2024-04-17"], "BE": ["2024-06-09"], "BG": ["2024-06-09", "2024-10-27"], "AT": ["2024-09-29"],
    "LT": ["2024-10-13"], "IE": ["2024-11-29"], "IS": ["2024-11-30"], "RO": ["2024-12-01"], "DE": ["2025-02-23"],
    "NO": ["2025-09-08"], "CZ": ["2025-10-03"],
}
# MDR milestones as they were known at each date: date of application 26 May 2020, moved to 26 May 2021
# (Reg. 2020/561, adopted 24 Apr 2020); legacy-device transition to 26 May 2024; extended by Reg. 2023/607
# (20 Mar 2023) to end-2027 (class III and IIb implantable) and end-2028 (the rest).
MDR_KNOWN = [("2020-04-24", "2020-05-26"), ("2021-05-26", "2021-05-26"), ("2023-03-20", "2024-05-26")]
# Hannes's MDR_DEADLINES (training-data/pipeline/extract_signal_features.py), by his 5-digit CPV, on our groups.
MDR_HANNES = {"3315": "2026-05-26", "3311": "2027-12-31", "3317": "2027-12-31", "3314": "2027-12-31",
              "3310": "2027-12-31", "3316": "2028-05-26", "3319": "2028-05-26", "3318": "2028-05-26"}


def months_between_ts(a, b):
    return (b - a).dt.days / 30.44


def elections(p):
    """HE_: national elections before the cutoff (ParlGov, plus ELECTIONS_EXTRA)."""
    e = pd.read_csv(ROOT / "data_raw" / "parlgov" / "view_election.csv", usecols=["country_name_short", "election_type",
                                                                                   "election_date"])
    e = e[e.election_type == "parliament"].assign(country=e.country_name_short.map(ISO3))
    e = e.dropna(subset=["country"])[["country", "election_date"]].drop_duplicates()
    extra = pd.DataFrame([(c, d) for c, ds in ELECTIONS_EXTRA.items() for d in ds], columns=["country", "election_date"])
    e = pd.concat([e, extra]).assign(date=lambda x: pd.to_datetime(x.election_date)).drop_duplicates(["country", "date"])
    e = e[e.date >= "2010-01-01"].sort_values("date")
    cc = p[["country", "cutoff"]].drop_duplicates()
    rows = []
    for (c, t), _ in cc.groupby(["country", "cutoff"]):
        d = e[(e.country == c) & (e.date < t)].date
        if d.empty:
            rows.append((c, t, np.nan, np.nan, np.nan, np.nan))
            continue
        m = (t - d.max()).days / 30.44
        rows.append((c, t, m, float(m <= 6), float(m <= 12), float(((t - d).dt.days <= 3 * 365).sum())))
    return pd.DataFrame(rows, columns=["country", "cutoff", "HE_months_since_election", "HE_post_election_6m",
                                       "HE_post_election_12m", "HE_elections_3y"])


def fiscal(p):
    """HF_: Hannes's fiscal-quarter table (training-data/external/external_fiscal.csv), country constant."""
    f = pd.read_csv(__import__("pipeline.common", fromlist=["REPO"]).REPO / "training-data" / "external" / "external_fiscal.csv").replace({"country": {"GR": "EL"}})
    q = f.set_index("country").q_spike.str[1].astype(int)
    mult = f.set_index("country").q_spike_multiplier
    cc = p[["country", "cutoff"]].drop_duplicates()
    sq = cc.country.map(q)
    cq = cc.cutoff.dt.quarter
    return cc.assign(HF_spike_next3m=(sq == cq).astype(float).where(sq.notna()),
                     HF_quarters_to_spike=((sq - cq) % 4).where(sq.notna()),
                     HF_spike_multiplier=cc.country.map(mult),
                     HF_q_pressure=((cc.country.isin(["CZ", "HR", "ES", "SE", "SK"]) & (cq == 4)) |
                                    ((cc.country == "FI") & (cq == 2))).astype(float))


def mdr(p):
    """HM_: months to the next MDR milestone as known at the cutoff; HMh_: Hannes's fixed deadlines."""
    g = p[["cpv4", "cutoff"]].drop_duplicates()
    def known(r):
        for until, ms in MDR_KNOWN:
            if r.cutoff < pd.Timestamp(until):
                return pd.Timestamp(ms)
        return pd.Timestamp("2027-12-31" if r.cpv4 == "3318" else "2028-12-31")
    nxt = g.apply(known, axis=1)
    m = months_between_ts(g.cutoff, nxt)
    h = months_between_ts(g.cutoff, pd.to_datetime(g.cpv4.map(MDR_HANNES)))
    return g.assign(HM_months_to_milestone=m, HM_within_12m=(m <= 12).astype(float),
                    HMh_months_to_deadline=h, HMh_within_12m=((h > 0) & (h <= 12)).astype(float).where(h.notna()),
                    HMh_past_deadline=(h <= 0).astype(float).where(h.notna()))


def health_spend(p):
    """HH_: health spending level and growth (Eurostat SHA and government accounts, World Bank), from iteration
    1's region-year table, already taken as of t-2. add_regional_B leaves this family out; Hannes's
    B_health_growth is the same idea (YoY growth of health spending as % of GDP)."""
    rp = pd.read_parquet(DATA / "panel_region_year.parquet")
    cols = ["B_health_exp_tot_hf_pc_gdp", "B_health_exp_tot_hf_pc_gdp_chg3y", "B_health_exp_tot_hf_eur_hab_chg3y",
            "B_gov_spend_health_pc_gdp_chg3y", "B_gov_capex_health_pc_gdp_chg3y", "B_wb_health_exp_per_cap_usd_chg3y"]
    r = rp[["nuts2", "year"] + cols].rename(columns={"nuts2": "buyer_nuts2", **{c: "HH_" + c[2:] for c in cols}})
    k = p[["buyer_nuts2", "cutoff"]].drop_duplicates().assign(year=lambda x: x.cutoff.dt.year)
    return k.merge(r, on=["buyer_nuts2", "year"], how="left").drop(columns="year")


def cascade(p):
    """HK_: calls in the same CPV group by any buyer (this one included) in the country (Hannes's
    B_region_cascade) and in the buyer's NUTS2, in the 3, 6 and 12 months before the cutoff, log1p. eForms re-versions are not calls."""
    d = pd.read_parquet(DATA / "ted_buyer_notices.parquet", columns=["pub", "kind", "country", "buyer_nuts2", "groups"])
    c = d[d.kind == "call"].explode("groups").rename(columns={"groups": "cpv4"}).dropna(subset=["cpv4"])
    out = []
    for t in sorted(p.cutoff.unique()):
        t = pd.Timestamp(t)
        f = {}
        for m in (3, 6, 12):
            w = c[(c.pub < t) & (c.pub >= t - pd.DateOffset(months=m))]
            f[f"HK_country_{m}m"] = w.groupby(["country", "cpv4"]).size()
            f[f"HK_nuts2_{m}m"] = w.groupby(["buyer_nuts2", "cpv4"]).size()
        out.append((t, f))
    k = p[["pair", "cutoff", "country", "buyer_nuts2", "cpv4"]]
    res = []
    for t, f in out:
        x = k[k.cutoff == t].copy()
        for name, s in f.items():
            key = ["country", "cpv4"] if "country" in name else ["buyer_nuts2", "cpv4"]
            x[name] = np.log1p(x.set_index(key).index.map(s).fillna(0).astype(float))
        res.append(x)
    r = pd.concat(res)
    r["HK_country_3m_vs_12m"] = r.HK_country_3m - r.HK_country_12m   # the "cascade": a recent burst against the year
    return r[["pair", "cutoff"] + [c for c in r if c.startswith("HK_")]]


def build_hannes_signal_features():
    """Step 26: Hannes's Predikt signals (training-data/, RESEARCH.md) rebuilt on this panel, so they can be
tested against the same base model and placebos as steps 13 and 22. Every value is dated so a cutoff only
sees what was known before it. His other signals are already in the panel under another name and are not
rebuilt: A_pin (Bd_months_since_pin, Bd_pins_12m), A_cycle (A_dueness, A_due_in_months), A_expiry and
A_contract_end (A_months_to_contract_end), B_single_bid (Bd_single_bid_rate), B_mod_count (Bd_changes_12m),
B_rrf_pressure (R_), A_equip_age (C_, A_imaging_7_10y), B_maintenance (I_), B_recent_award
(A_months_since_award). B_hhi is left out: TED has winner names only from Nov 2023, so no training cutoff
before 2024 could see it.

HE_  national elections (ParlGov, plus later elections listed in ELECTIONS_EXTRA): months since the last one,
     within 6 / 12 months after it (Hannes's post-election freeze), elections in 3 years. Hannes's own
     election table is a 2026 snapshot (last and next election only), so it cannot date past cutoffs.
HF_  fiscal quarter, Hannes's table: the spike quarter is the next 3 months, quarters to it, his multiplier,
     and his amp_q_pressure flag (Q4 in CZ/HR/ES/SE/SK, Q2 in FI).
HM_  MDR: months to the next milestone as known at the cutoff (date of application, its postponement, the
     2024 transition end, the 2023 extension to end-2027 / end-2028).
HMh_ MDR as Hannes coded it: fixed deadlines per CPV (his 2026-2028 dates) at every cutoff.
HH_  health spending level and 3-year growth (his B_health_growth), from iteration 1's region-year table.
HK_  regional cascade (his B_region_cascade): same-group calls in the country and NUTS2 in 3, 6, 12 months.

Output: data/panel_hannes_signals.parquet (pair, cutoff + HE_, HF_, HM_, HMh_, HH_, HK_)."""
    p = pd.read_parquet(DATA / "panel_buyer_cpv_quarter.parquet",
                        columns=["pair", "cpv4", "cutoff", "country", "buyer_nuts2"])
    out = (p.merge(elections(p), on=["country", "cutoff"], how="left")
            .merge(fiscal(p), on=["country", "cutoff"], how="left")
            .merge(mdr(p), on=["cpv4", "cutoff"], how="left")
            .merge(health_spend(p), on=["buyer_nuts2", "cutoff"], how="left")
            .merge(cascade(p), on=["pair", "cutoff"], how="left")
            .drop(columns=["cpv4", "country", "buyer_nuts2"]))
    out.to_parquet(DATA / "panel_hannes_signals.parquet", index=False)
    d = out.drop(columns=["pair", "cutoff"])
    print(len(out), "rows")
    print(pd.DataFrame({"filled": d.notna().mean(), "mean": d.mean(), "nonzero": (d.fillna(0) != 0).mean()}).round(3).to_string())
