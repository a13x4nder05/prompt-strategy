"""Widened Finland verification of the EU chain model (trained without any Finnish data, sources/11_eu_chain.py).

What is widened compared with 11's Finland holdout (10 scorable projects):
  1. Projects from both Hilma (national + EU notices, 2017-01..2023-08) and TED (CPV 45215*, 2016-11..2026-11):
     construction notices of health buyers naming a health building, deduplicated per region and title.
  2. Medtech calls from both Hilma (to 2023-08) and TED Finland (to 2026-11), deduplicated across the two sources
     (same region and CPV group within 21 days = one call).
  3. Buyers keyed by REGION, so the 2023 reform is followed: a hospital district's project and its successor
     wellbeing services county's later tenders count as the same buyer (Itä-Savo -> Etelä-Savo, Länsi-Pohja ->
     Lappi, Kymsote/Carea -> Kymenlaakso, etc.).
Cutoff = the first construction notice. Label: a medtech call in the CPV group within 36 months.
Scored: cutoffs up to 2023-11-28 (36 months of TED left). After 2023-08 only TED-level calls are visible (Hilma's
avp index ends), so a second score is given on cutoffs up to 2020-08-31, where both sources cover the window.

Outputs: results/fi_wide_metrics.json, results/fi_wide_rows.csv (project x group, prediction, outcome, sources)
Usage: python sources/12_finland_wide.py   (after 11_eu_chain.py has written models/eu_*.json)
"""
import importlib.util, json, pathlib, re, sys
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
BP = HERE.parent
spec = importlib.util.spec_from_file_location("eu", HERE / "11_eu_chain.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
fe, read_jsonl = eu.fe, eu.read_jsonl
RES, MOD = BP / "results", BP / "models"
H, TED_END, HILMA_END = 36, pd.Timestamp("2026-11-28"), pd.Timestamp("2023-08-31")

REGIONS = [  # (key, regex on buyer name); successors after the 2023 reform share the key
    ("hus", r"helsingin ja uudenmaan|\bhus\b|hus[- ]kiinteist|hus-yhtym"), ("helsinki", r"helsingin kaupunki|helsingin sosiaali"),
    ("ita-uusimaa", r"itä-uudenmaan"), ("keski-uusimaa", r"keski-uudenmaan"), ("lansi-uusimaa", r"länsi-uudenmaan"),
    ("vantaa-kerava", r"vantaan ja keravan"), ("varsinais-suomi", r"varsinais-suom|tyks|varha"),
    ("satakunta", r"satakun"), ("kanta-hame", r"kanta-häme|kanta-hämeen|oma häme"), ("pirkanmaa", r"pirkanma|\btays\b|pirha"),
    ("paijat-hame", r"päijät-häme|päijät-hämeen|phhyky|hyvinvointiyhtymä"), ("kymenlaakso", r"kymenlaak|kymsote|carea"),
    ("etela-karjala", r"etelä-karjal|eksote"), ("etela-savo", r"etelä-savo|etelä-savon|essote|itä-savo|sosteri|mikkelin"),
    ("pohjois-savo", r"pohjois-savo|pohjois-savon|\bkys\b|kuopion yliopistollinen"), ("pohjois-karjala", r"pohjois-karjal|siun sote|siunsote"),
    ("keski-suomi", r"keski-suom|hyvaks|ksshp"), ("etela-pohjanmaa", r"etelä-pohjanma|\bepshp\b|hyvaep"),
    ("pohjanmaa", r"vaasan|vasa sjukv|pohjanmaan hyvinvointialue|österbotten"), ("keski-pohjanmaa", r"keski-pohjanma|soite|kiuru"),
    ("pohjois-pohjanmaa", r"pohjois-pohjanma|pohde|\boys\b|oulun yliopistollinen"), ("kainuu", r"kainuu"),
    ("lappi", r"\blapin|lappi|länsi-pohja|lapha"), ("ahvenanmaa", r"ålands|ahvenanmaa"),
]
HEALTH_BUYER = re.compile(r"(?i)sairaanhoitopiir|hyvinvointialue|hyvinvointiyhtymä|\bHUS\b|helsingin ja uudenmaan|kuntayhtym|sairaala|"
                          r"\btays\b|oma häme|soite|eksote|siun sote|essote|kymsote|carea|sosteri|perusturva|terveydenhuol|"
                          r"kiinteistö.*(sairaal|tays|sote|hus)")
HEALTH_BLD = re.compile(r"(?i)sairaal|terveyskeskus|terveysasem|hyvinvointikesk|päivystys|sote-kesk|sotekesk|\btays\b|\bassi\b|"
                        r"leikkaus|psykiatri|synnytys|kuntoutus|vuodeosast|teho-osast|laborator|kuvantami|osastorakennus|"
                        r"lisärakennus|hoitokesk|hoivakoti|palvelutalo|palveluasu")


def region(name):
    n = str(name or "").lower()
    for k, rx in REGIONS:
        if re.search(rx, n):
            return k
    return None


def cpvs(c):
    return re.findall(r"\b\d{8}\b", " ".join(c) if isinstance(c, list) else str(c or ""))


def hilma():
    d = pd.read_json(BP / "data_raw" / "hilma_notices.jsonl", lines=True)
    d = d[~d.isCorrigendum.fillna(False).astype(bool)].copy()
    d["date"] = pd.to_datetime(d.datePublished, utc=True, errors="coerce", format="ISO8601").dt.tz_localize(None).dt.normalize()
    d["cpv"] = d.cpvCodes.apply(cpvs)
    d["title"] = d.projectTitle.fillna("").astype(str)
    d["org"] = d.organisationName.fillna("").astype(str)
    d["region"] = d.org.map(region)
    d["proc"] = d.procurementProjectId.fillna(d.id).astype(str)
    return d[d.org.str.contains(HEALTH_BUYER) & d.region.notna()]


def ted_fin(kind):
    out = []
    path = eu.RAW / ("ted_inst/ted_inst_*.jsonl" if kind == "inst" else "ted_buyer/ted_med_*.jsonl")
    for x in read_jsonl(path):
        if eu.first(x.get("buyer-country")) != "FIN":
            continue
        out.append(x)
    return out


def main():
    meta = json.loads((MOD / "eu_model_meta.json").read_text())
    h = hilma()
    # ---- medtech calls: Hilma + TED, deduplicated across sources
    hm = h[h.cpv.apply(lambda c: any(x.startswith("331") or x == "33000000" for x in c))]
    hm = hm.sort_values("date").drop_duplicates("proc")
    ev = [(r.region, g, r.date, "hilma", r.title, f"https://www.hankintailmoitukset.fi/fi/public/procedure/{r.proc}/enotice/{r.id}/")
          for r in hm.itertuples() for g in {("3300" if x == "33000000" else x[:4]) for x in r.cpv if x.startswith("331") or x == "33000000"}]
    for x in ted_fin("med"):
        if not str(x.get("notice-type", "")).startswith("cn"):
            continue
        rg = region(eu.first(x.get("buyer-name")))
        if not rg:
            continue
        gs = {("3300" if str(v)[:8] == "33000000" else str(v)[:4]) for v in (x.get("classification-cpv") or [])
              if str(v).startswith("331") or str(v)[:8] == "33000000"}
        pub = x.get("publication-number")
        t = x.get("title-proc"); t = " ".join(map(str, t)) if isinstance(t, list) else str(t or "")
        for g in gs:
            ev.append((rg, g, eu.tdate(x.get("publication-date")), "ted", t, f"https://ted.europa.eu/en/notice/-/detail/{pub}"))
    ev = pd.DataFrame(ev, columns=["owner", "group", "date", "source", "title", "url"]).dropna(subset=["date"]).sort_values("date")
    keep, last = [], {}
    for i, r in enumerate(ev.itertuples()):                 # same region + group within 21 days = one call
        k = (r.owner, r.group)
        if k in last and (r.date - last[k]).days <= 21:
            continue
        last[k] = r.date; keep.append(i)
    ev = ev.iloc[keep].reset_index(drop=True)
    print("medtech calls (region x group, deduplicated)", len(ev), ev.source.value_counts().to_dict())

    # ---- construction projects: Hilma + TED
    hc = h[h.cpv.apply(lambda c: any(x.startswith("45") for x in c)) &
           (h.title.str.contains(HEALTH_BLD) | h.cpv.apply(lambda c: any(x.startswith("45215") for x in c)))]
    pr = [{"owner": r.region, "country": "FIN", "buyer": r.org, "title": r.title, "date": r.date, "cpv": r.cpv,
           "value": pd.to_numeric(r.estimatedValue, errors="coerce"), "end": pd.NaT, "activity": "health", "source": "hilma",
           "url": f"https://www.hankintailmoitukset.fi/fi/public/procedure/{r.proc}/enotice/{r.id}/"} for r in hc.itertuples()]
    for x in ted_fin("inst"):
        cp = [str(v)[:8] for v in (x.get("classification-cpv") or [])]
        nt = str(x.get("notice-type", ""))
        if not any(v.startswith("45215") for v in cp) or not (nt.startswith("cn") or nt.startswith("pin")):
            continue
        rg = region(eu.first(x.get("buyer-name")))
        if not rg:
            continue
        t = x.get("title-proc"); t = " ".join(map(str, t)) if isinstance(t, list) else str(t or "")
        ends = [eu.tdate(v) for v in (x.get("contract-duration-end-date-lot") or [])]; ends = [v for v in ends if pd.notna(v)]
        pr.append({"owner": rg, "country": "FIN", "buyer": eu.first(x.get("buyer-name")), "title": t, "date": eu.tdate(x.get("publication-date")),
                   "cpv": cp, "value": pd.to_numeric(eu.first(x.get("tender-value")), errors="coerce"), "end": max(ends) if ends else pd.NaT,
                   "activity": str(eu.first(x.get("main-activity")) or "health"), "source": "ted",
                   "url": f"https://ted.europa.eu/en/notice/-/detail/{x.get('publication-number')}"})
    d = pd.DataFrame(pr).dropna(subset=["date"])
    d = d[~d.title.str.contains(r"(?i)huolto|kunnossapi|ylläpi|siivous")]            # maintenance contracts are not projects
    d["key"] = d.title.str.lower().str.replace(r"keskeytysilmoitus|tietopyyntö|osallistumispyyntö|[^a-zåäö ]", " ", regex=True).str.split().str[:8].str.join(" ")
    d = d.sort_values("date")
    p = d.groupby(["owner", "key"], sort=False).agg(
        country=("country", "first"), buyer=("buyer", "first"), title=("title", "first"), cutoff=("date", "min"),
        cpv=("cpv", lambda s: sorted({v for l in s for v in l})), value=("value", "max"), end=("end", "max"),
        activity=("activity", "first"), sources=("source", lambda s: sorted(set(s))), urls=("url", lambda s: list(s)[:5])).reset_index()
    print("Finnish projects", len(p), "by source", p.sources.astype(str).value_counts().to_dict())

    f = eu.features(p)
    rows = f.loc[f.index.repeat(len(fe.GROUPS))].reset_index(drop=True)
    rows["group"] = fe.GROUPS * len(f)
    rows = fe.clock(rows, ev[["owner", "group", "date"]])
    key = [rows.group, rows.cutoff.dt.year]
    for c in fe.COUNT_COLS:
        rows[c + "_pct"] = rows.groupby(key)[c].rank(pct=True).astype("float32")
    rows = fe.add_rules(rows, "law_set")
    rows["y"] = (rows.next_m <= H).astype("int8")
    rows["scored"] = rows.cutoff <= TED_END - pd.DateOffset(months=H)
    rows["both_sources"] = rows.cutoff <= HILMA_END - pd.DateOffset(months=H)

    cols, cats = meta["cols"], meta["cats"]
    m = xgb.Booster(); m.load_model(MOD / "eu_might.json")
    q = xgb.Booster(); q.load_model(MOD / "eu_timing_quantiles.json")
    X = eu.to_x(rows, cols, cats)
    dm = xgb.DMatrix(X, enable_categorical=True)
    rows["p"] = m.predict(dm, iteration_range=(0, meta["might_best_iteration"] + 1))
    qq = q.predict(dm, iteration_range=(0, meta["timing_best_iteration"] + 1))
    w80, w90 = meta["calibration_widen_months"]["80"], meta["calibration_widen_months"]["90"]
    rows["t_q10"], rows["t_q50"], rows["t_q90"] = qq[:, 0], qq[:, 1], qq[:, 2]
    rows["t80_lo"], rows["t80_hi"] = qq[:, 0] - w80, qq[:, 2] + w80
    rows["t90_lo"], rows["t90_hi"] = qq[:, 0] - w90, qq[:, 2] + w90

    met = {"projects": int(len(p)), "projects_scored": int(rows[rows.scored].pid.nunique()),
           "projects_both_sources": int(rows[rows.both_sources].pid.nunique()), "medtech_calls": int(len(ev)),
           "regions": int(p.owner.nunique())}
    for name, sub in (("scored_to_2023_11", rows[rows.scored]), ("both_sources_to_2020_08", rows[rows.both_sources])):
        y, s = sub.y.to_numpy(), sub.p.to_numpy()
        if not 0 < y.sum() < len(y):
            continue
        qt = sub.A_quiet.to_numpy() == 1
        base = sub.group.map(meta["group_rate_train"]).to_numpy()
        freq = sub.A_calls_3y.fillna(0).to_numpy() - 0.001 * sub.A_months_since_call.fillna(999).to_numpy()
        met[name] = {"model": eu.metrics(y, s, qt), "baseline_frequency": eu.metrics(y, freq, qt),
                     "baseline_group_rate": eu.metrics(y, base, qt),
                     "calibration": sub.assign(b=pd.cut(sub.p, [0, .2, .4, .6, .8, .9, 1.0])).groupby("b", observed=True)
                         .y.agg(["size", "mean"]).round(3).reset_index().astype(str).to_dict("records")}
        e = sub[sub.y == 1]
        t = e.next_m.to_numpy()
        if len(e) >= 10:
            err = np.abs(e.t_q50.to_numpy() - t)
            met[name]["timing"] = {"events": int(len(e)), "median_abs_err_months": round(float(np.median(err)), 2),
                                   "within_6m": round(float((err <= 6).mean()), 3), "within_12m": round(float((err <= 12).mean()), 3),
                                   "baseline_median_abs_err_months": round(float(np.median(np.abs(np.median(t) - t))), 2),
                                   "calibrated80_coverage": round(float(((t >= e.t80_lo) & (t <= e.t80_hi)).mean()), 3),
                                   "calibrated90_coverage": round(float(((t >= e.t90_lo) & (t <= e.t90_hi)).mean()), 3),
                                   "calibrated80_median_width_months": round(float(np.median(e.t80_hi - e.t80_lo)), 1)}
        print(name, json.dumps(met[name]["model"]), "| freq", met[name]["baseline_frequency"]["auc"], "| timing", met[name].get("timing"))
    (RES / "fi_wide_metrics.json").write_text(json.dumps(met, indent=1, ensure_ascii=False, default=str))
    out = rows.join(p[["owner", "buyer", "title", "sources", "urls"]].rename(columns={"owner": "region"}), on="pid")
    out[["pid", "region", "buyer", "title", "cutoff", "sources", "urls", "group", "p", "y", "next_m", "t_q50", "t80_lo", "t80_hi",
         "scored", "both_sources", "P_facility", "P_work", "R_any_required", "A_calls_3y"]].to_csv(RES / "fi_wide_rows.csv", index=False)
    # actual calls per region for the timeline spikes
    ev.to_csv(RES / "fi_wide_medtech_calls.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
