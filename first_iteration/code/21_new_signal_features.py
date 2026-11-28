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

Output: data/panel_new_signals.parquet (pair, cutoff + N_, C_, R_ columns)."""
import importlib.util, pathlib
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process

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


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, CODE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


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


if __name__ == "__main__":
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
