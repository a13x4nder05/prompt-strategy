"""Step 3: new medtech publishers. Events, a cutoff panel, and a model test with placebo and family ablation.

Event ("new publisher"): a buyer publishes a medtech call (CPV 331* / 33000000; TED/Hilma contract notice,
ANAC open/restricted/negotiated procedure) and had published NO medtech call in the L months before.
  subtype "first ever": no medtech call anywhere in the arena's history before (history >= L months)
  subtype "returning":  an earlier medtech call exists, but more than L months back
L = 36 months (eu, it), 24 (fi, whose history is shorter).

Panel: at each quarterly cutoff c, one row per CANDIDATE: a buyer seen in any source of the arena before c
(medtech notices of other kinds, precursor notices, national-portal records) with no medtech call in
[c - L, c). Target y = a medtech call in [c, c + 12 months). Every feature uses notices dated before c only.
Buyers never seen before c cannot be ranked; their share of events is reported as "unseen" (coverage).

Test, as first_iteration step 8: 70/15/15 time-ordered split of the cutoffs, purged so every fitting window
closes before the evaluated period starts; validation = model fitted on train; test = refitted on train +
validation. Gradient boosting (sklearn HistGradientBoosting, step 8 settings), 3 seeds; frequency baseline
(all notices of the buyer in 36 months, no model); placebo columns (random per buyer, per country-year);
each family added to the base and removed from the full set. Metrics: AUC, average precision, precision in
the top 100 and top 1,000 per cutoff (mean over cutoffs).

Usage: python 03_new_publishers.py eu|it|fi"""
import sys, re
import numpy as np, pandas as pd
from common import DATA, RES, log, time_split, run_suite, summarise, metrics, dump_json

ARENA = sys.argv[1] if len(sys.argv) > 1 else "eu"
CFG = {
    "eu": dict(L=36, start="2016-11-01", end="2026-11-30", first_cut="2020-01-01", last_cut="2025-10-01"),
    "it": dict(L=36, start="2018-01-01", end="2026-11-30", first_cut="2021-01-01", last_cut="2025-10-01"),
    "fi": dict(L=24, start="2018-04-01", end="2023-08-31", first_cut="2020-04-01", last_cut="2022-07-01"),
}[ARENA]
H = 12
MIN_LEAF = 100 if ARENA == "eu" else 20   # small arenas: few positives, rare signals
OUT = RES / ARENA
OUT.mkdir(parents=True, exist_ok=True)
M = pd.DateOffset(months=1)

# ---------------- names: organisation-type keywords (time-invariant) ----------------
KW = {
    "kw_hospital": r"hospital|hopital|ospedal|krankenhaus|klinik|clinic|szpital|sairaala|ziekenhuis|sjukhus|"
                   r"nemocnic|bolnic|bolnisn|kórház|korhaz|spital|ligonin|slimnic|haigla|nosokom|sygehus|"
                   r"hospitalar|hospitalario|chu |\bch |\bchr\b|policlinic|ircss|irccs|azienda ospedaliera",
    "kw_university": r"univers|academ|akadem|politecn|hochschul|yliopisto|uniwersytet|universit|college",
    "kw_health_auth": r"\basl\b|\bausl\b|\basp\b|\bats\b|\basst\b|azienda sanitaria|azienda usl|unita sanitaria|"
                      r"health service|health board|sanitar|sanidad|servicio .*salud|sairaanhoitopiiri|"
                      r"hyvinvointialue|wellbeing|landsting|region |regione|\bregion\b|kraj|wojew|"
                      r"saude|sante|ars |gesundheit",
    "kw_municipality": r"\bcomune\b|municip|gemeente|gemeinde|\bstadt\b|\bgmina\b|\bmiasto\b|kommun|kunta|kaupunki|"
                       r"concello|ayuntamiento|ajuntament|\bcamara municipal|commune|\bville\b|obcina|mesto|"
                       r"\bcity\b|county|provincia|landkreis|kreis",
    "kw_central": r"central|centrale|consip|zentral|hankinta|acquisti|committenza|purchasing|compras|achats|"
                  r"\bresah\b|\bugap\b|\bcpb\b|aggregat|soresa|intercent|estar|\bares\b",
    "kw_research": r"institut|istituto|instituto|research|ricerca|forschung|cnr|inserm|fondazione|foundation|"
                   r"stiftung|fundacion|fundacao",
    "kw_care": r"\brsa\b|care home|pflege|seniori|anzian|residenz|domov|dps |hospice|kuntoutus|rehab",
    "kw_company": r"\bspa\b|\bs p a\b|\bsrl\b|\bgmbh\b|\bag\b|\bsa\b|\bsp z o o\b|\bs r o\b|\boy\b|\bab\b|\bbv\b|"
                  r"\bnv\b|\bltd\b|\bkft\b|\bd o o\b|\bsl\b|\blda\b|\bsas\b",
    "kw_defence": r"defen|militar|armed forces|wojsk|army|army|bundeswehr|police|policja|polizia|carabinier|"
                  r"guardia|puolustus|esercito|marina|fire|vigili",
    "kw_lab_vet": r"laborat|veterin|zooprofil|diagnost",
}
KW_RE = {k: re.compile(v) for k, v in KW.items()}


def name_flags(names):
    n = names.fillna("").str.lower()
    return pd.DataFrame({k: n.str.contains(r).astype("int8") for k, r in KW_RE.items()}, index=names.index)


# ---------------- events ----------------
def load():
    d = pd.read_parquet(DATA / f"notices_{ARENA}.parquet")
    d = d[(d.date >= CFG["start"]) & (d.date <= CFG["end"])].copy()
    d["is_call"] = d.med & (d.kind == "call")
    if ARENA == "eu":   # the target and the "known medtech calls" are TED calls; national records are features
        d["is_call"] = d.is_call & (d.src == "ted_med")
    return d.sort_values("date").reset_index(drop=True)


def events(d):
    c = d[d.is_call][["buyer", "date"]].drop_duplicates()
    c = c.sort_values(["buyer", "date"])
    c["prev"] = c.groupby("buyer").date.shift()
    L = pd.DateOffset(months=CFG["L"])
    c = c[c.date >= pd.Timestamp(CFG["start"]) + L]
    e = c[c.prev.isna() | (c.prev < c.date - L)].copy()
    e["subtype"] = np.where(e.prev.isna(), "first_ever", "returning")
    return e


# ---------------- panel ----------------
def months_since(c, s):
    return ((c - s).dt.days / 30.44).astype("float32")


def snapshot(d, c, first_seen, ever_call_last):
    """Candidate rows and features at cutoff c (notices before c only)."""
    L = pd.DateOffset(months=CFG["L"])
    past = d[d.date < c]
    p36 = past[past.date >= c - pd.DateOffset(months=36)]
    p12 = past[past.date >= c - pd.DateOffset(months=12)]
    calls_L = past[past.is_call & (past.date >= c - L)].buyer.unique()
    known = past.buyer.unique()
    cand = pd.Index(np.setdiff1d(known, calls_L))
    f = pd.DataFrame(index=cand)
    f.index.name = "buyer"

    def cnt(frame, mask, name):
        f[name] = frame[mask].groupby("buyer").size().reindex(cand).fillna(0).astype("float32")

    def since(mask, name):
        last = past[mask].groupby("buyer").date.max().reindex(cand)
        f[name] = months_since(c, last)

    # base: size and age in the data
    cnt(p36, slice(None), "base_n_any_36m")
    cnt(p12, slice(None), "base_n_any_12m")
    f["base_months_known"] = months_since(c, first_seen.reindex(cand))
    since(slice(None), "base_months_since_any")
    # precursors (CPV-pulled, all buyers)
    fam = past.fam.map(lambda x: ",".join(x) if isinstance(x, (list, np.ndarray)) else (x or ""))
    for fm in ("building", "maint", "medit", "healthsvc", "pharma", "lab"):
        m = fam.str.contains(fm)
        if not m.any():
            continue
        m36, m12 = m.loc[p36.index], m.loc[p12.index]
        cnt(p36, m36.values, f"prec_{fm}_36m")
        cnt(p12, m12.values, f"prec_{fm}_12m")
        since(m.values, f"prec_{fm}_months_since")
        if fm == "building":
            cnt(p36, (m36 & (p36.kind == "call")).values, "prec_building_calls_36m")
    # medtech activity other than own calls
    med = past.med
    for k in ("pin", "award", "direct", "callof", "change", "delegated"):
        mk = med & (past.kind == k)
        if ARENA == "eu":
            mk = mk & (past.src == "ted_med")
        if mk.any():
            cnt(p36, mk.loc[p36.index].values, f"med_{k}_36m")
            since(mk.values, f"med_{k}_months_since")
    if ARENA == "eu":   # national portals (OpenTender): medtech bought below / outside TED
        nat = past.src == "ot_nat"
        cnt(p36, nat.loc[p36.index].values, "nat_records_36m")
        cnt(p36, (nat & (past.kind == "call")).loc[p36.index].values, "nat_calls_36m")
        cnt(p36, (nat & (past.kind == "direct")).loc[p36.index].values, "nat_direct_36m")
        since(nat.values, "nat_months_since")
        # buyer type from TED precursor notices
        ti = past[past.src == "ted_inst"]
        act = ti.groupby("buyer").activity.agg(lambda s: ",".join(s))
        leg = ti.groupby("buyer").legal.agg(lambda s: ",".join(s))
        f["type_activity_health"] = act.reindex(cand).fillna("").str.contains("health").astype("int8")
        f["type_known"] = act.reindex(cand).notna().astype("int8")
        for lt in ("body-pl", "ra", "la", "cga", "pub-undert"):
            f[f"type_legal_{lt}"] = leg.reindex(cand).fillna("").str.contains(rf"\b{lt}\b").astype("int8")
        cnt(p36, (p36.eu_funds == True).values, "funds_eu_36m")
    if ARENA == "it":
        cnt(p36, (p36.pnrr == True).values, "funds_pnrr_36m")
        vb = p36[p36.fam == "building"].groupby("buyer").value.sum()
        f["funds_building_value_36m"] = np.log1p(vb.reindex(cand).fillna(0)).astype("float32")
    # dormant: earlier medtech calls (before c - L)
    lastc = ever_call_last(c).reindex(cand)
    f["dorm_had_call"] = lastc.notna().astype("int8")
    f["dorm_months_since_call"] = months_since(c, lastc)
    # peers: medtech calls and new publishers nearby in the last 12 months
    key = "nuts2" if (ARENA in ("eu", "fi") and "nuts2" in d) else None
    bc = past.groupby("buyer").country.first().reindex(cand)
    f["country"] = bc.values
    calls12 = p12[p12.is_call]
    f["peer_country_calls_12m"] = bc.map(calls12.groupby("country").size()).fillna(0).astype("float32").values
    if key:
        bn = past.dropna(subset=[key]).groupby("buyer")[key].agg(lambda s: s.mode().iat[0]).reindex(cand)
        f["peer_nuts2_calls_12m"] = bn.map(calls12.dropna(subset=[key]).groupby(key).size()).fillna(0).astype("float32").values
    return f


def build_panel(d, ev):
    first_seen = d.groupby("buyer").date.min()
    calls = d[d.is_call][["buyer", "date"]]
    L = pd.DateOffset(months=CFG["L"])

    def ever_call_last(c):
        x = calls[calls.date < c - L]
        return x.groupby("buyer").date.max()

    cuts = pd.date_range(CFG["first_cut"], CFG["last_cut"], freq="QS")
    names = d.groupby("buyer").name.agg(lambda s: s.mode().iat[0] if len(s.mode()) else s.iat[0])
    rows, cov = [], []
    for c in cuts:
        f = snapshot(d, c, first_seen, ever_call_last)
        win = ev[(ev.date >= c) & (ev.date < c + pd.DateOffset(months=H))]
        y = set(win.buyer)
        f["y"] = f.index.isin(y).astype("int8")
        f["cutoff"] = c
        rows.append(f.reset_index())
        evb = win.drop_duplicates("buyer")
        seen = evb.buyer.isin(first_seen[first_seen < c].index)
        cov.append(dict(cutoff=c.date(), events=len(evb), seen_before=int(seen.sum()),
                        first_ever=int((evb.subtype == "first_ever").sum()), candidates=len(f), positives=int(f.y.sum())))
        log(f"  {c.date()}: {len(f):,} candidates, {f.y.sum():,} new publishers in 12m "
            f"({len(evb):,} events, {seen.mean():.0%} seen before)")
    p = pd.concat(rows, ignore_index=True)
    nf = name_flags(names)
    p = p.join(nf, on="buyer")
    p["country"] = p.country.astype("category")
    p["base_quarter"] = p.cutoff.dt.quarter.astype("int8")
    return p, pd.DataFrame(cov)


def lifts(p):
    """Univariate check on train cutoffs only: event rate with / without each binary-ised signal."""
    out = []
    for c in [c for c in p.columns if c.startswith(("prec_", "med_", "nat_", "kw_", "type_", "funds_", "dorm_had"))
              and "months_since" not in c]:
        x = p[c].fillna(0) > 0
        if x.sum() < 30:
            continue
        out.append(dict(feature=c, share_rows=float(x.mean()), rate_with=float(p.y[x].mean()),
                        rate_without=float(p.y[~x].mean()), lift=float(p.y[x].mean() / max(p.y[~x].mean(), 1e-9)),
                        share_of_events=float(p.y[x].sum() / max(p.y.sum(), 1))))
    return pd.DataFrame(out).sort_values("lift", ascending=False)


def main():
    d = load()
    log(f"{ARENA}: {len(d):,} notices, {d.buyer.nunique():,} buyers, {d.is_call.sum():,} medtech calls")
    ev = events(d)
    ev.to_parquet(DATA / f"events_{ARENA}.parquet", index=False)
    by_year = ev.groupby([ev.date.dt.year, "subtype"]).size().unstack(fill_value=0)
    log("new-publisher events by year:\n" + by_year.to_string())
    # how many medtech calls come from new publishers (share of the market a pair-level model cannot see)
    calls = d[d.is_call]
    share = (ev.groupby(ev.date.dt.year).size() / calls[calls.date >= ev.date.min()].groupby(calls.date.dt.year)
             .buyer.nunique()).rename("new_publishers_per_calling_buyer")
    p, cov = build_panel(d, ev)
    p.to_parquet(DATA / f"panel_{ARENA}.parquet", index=False)
    cov.to_csv(OUT / "coverage_by_cutoff.csv", index=False)

    split = time_split(p.cutoff, H)
    log("split: " + ", ".join(f"{k}={[str(x.date()) for x in v][:1]}..{[str(x.date()) for x in v][-1:]}({len(v)})"
                              for k, v in split.items()))
    tr = p[p.cutoff.isin(split["train"])]
    lifts(tr).to_csv(OUT / "univariate_lift_train.csv", index=False)

    # placebo: random per buyer and per country x year
    rng = np.random.default_rng(0)
    ub = p.buyer.unique()
    for i in range(3):
        p[f"pl_buyer{i}"] = p.buyer.map(dict(zip(ub, rng.normal(size=len(ub))))).astype("float32")
    cy = (p.country.astype(str) + p.cutoff.dt.year.astype(str))
    ucy = cy.unique()
    for i in range(2):
        p[f"pl_cy{i}"] = cy.map(dict(zip(ucy, rng.normal(size=len(ucy))))).astype("float32")

    cols = lambda pre: [c for c in p.columns if c.startswith(pre)]
    base = cols("base_") + (["country"] if ARENA == "eu" else [])
    fams = {"precursor_building": cols("prec_building"),
            "precursor_maint": cols("prec_maint"),
            "precursor_medit": cols("prec_medit"),
            "medtech_other_notices": cols("med_"),
            "dormant_history": cols("dorm_"),
            "name_type": cols("kw_") + cols("type_"),
            "peers": cols("peer_"),
            "funds": cols("funds_"),
            "national_portal": cols("nat_"),
            "other_cpv": cols("prec_healthsvc") + cols("prec_pharma") + cols("prec_lab"),
            "placebo": cols("pl_")}
    fams = {k: v for k, v in fams.items() if v}
    log("families: " + ", ".join(f"{k}({len(v)})" for k, v in fams.items()))
    scores, imp = run_suite(p, "y", fams, base, "base_n_any_36m", split, ARENA, min_leaf=MIN_LEAF)
    scores.to_csv(OUT / "scores_by_seed.csv", index=False)
    s = summarise(scores)
    s.to_csv(OUT / "scores.csv", index=False)
    if imp is not None:
        imp.to_csv(OUT / "permutation_importance_test.csv", index=False)
    # segment: first-ever publishers vs returning (dormant) ones, on test, full model vs baseline
    summ = dict(arena=ARENA, config=CFG, horizon_months=H,
                split={k: [str(x.date()) for x in v] for k, v in split.items()},
                panel_rows=int(len(p)), panel_buyers=int(p.buyer.nunique()), positives=int(p.y.sum()),
                events_by_year=by_year.reset_index().to_dict(orient="records"),
                new_publishers_per_calling_buyer=share.round(4).to_dict(),
                coverage=dict(events=int(cov.events.sum()), seen_before=int(cov.seen_before.sum()),
                              share_seen=float(cov.seen_before.sum() / max(cov.events.sum(), 1))))
    dump_json(summ, OUT / "summary.json")
    log(s[["phase", "set", "auc", "ap", "p@100", "p@1000", "base_rate", "auc_vs_placebo", "ap_vs_placebo"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
