"""EU-wide chain model: health/social building construction notice on TED -> the same buyer's medtech calls.

Data already in the repo (first_iteration pulls): TED construction notices with CPV 45215* (data_raw/ted_inst,
Nov 2016 - Nov 2026, all EU/EEA) and TED medtech notices (data_raw/ted_buyer, 2010 - Nov 2026).
Buyer = country + normalised name (as first_iteration step 7). Project = a construction call/PIN, deduplicated per
buyer + normalised title; cutoff = its first notice (construction tender), so only design-stage and earlier
information is used. Features as in building_projects/fe.py, built from what TED carries in every language:
  P_  facility (from the 45215 sub-code: hospital / care home / other social), work type (multilingual title
      keywords), log value, year, planned duration (contract end date on the notice minus the cutoff)
  U_  units from the 45215 sub-codes (45215142 ICU, 45215143/45 imaging, 45215146 lab, 45215148 cath lab) and
      title keywords (Italian, Finnish, English, German, French, Spanish, Polish, Swedish)
  R_  CPV groups the units require (fe.RULES, Italian equipment law); law layer for Finland (VNa 583/2017)
  A_  the buyer's medtech clock before the cutoff, as within-country percentiles where counts differ by country
Label y_might: the buyer publishes a medtech call (TED cn-*) in the group within 36 months after the cutoff.
Split: Finland is held out entirely (the verification country). The rest, observable for 36 months, ordered by
cutoff: 70% train / 15% validation (early stopping) / 15% test. Baselines, placebo and family ablation as in
first_iteration/code/08_buyer_model.py. Timing: months from the cutoff to the first call, given one, with an
80% interval (quantile models at 10% and 90%) and its coverage.

Outputs: building_projects/results/eu_chain_metrics.json, building_projects/models/eu_*.json,
         building_projects/results/eu_chain_finland.csv
Usage: python sources/11_eu_chain.py
"""
import json, pathlib, re, sys, time, unicodedata
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
BP = HERE.parent
sys.path.insert(0, str(BP)); sys.path.insert(0, str(BP.parent / "first_iteration" / "code"))
import fe  # noqa: E402
from jsonl_io import read_jsonl  # noqa: E402

RAW = BP.parent / "first_iteration" / "data_raw"
RES, MOD = BP / "results", BP / "models"
H = 36
END = pd.Timestamp("2026-11-28")
SEED = 0
import os
ALIASES = os.environ.get("EU_ALIASES") == "1"          # map buyers to clusters from sources/15_buyer_aliases.py
NATIONAL = os.environ.get("EU_NATIONAL") == "1"        # add OpenTender national construction (sources/14)
SUFFIX = ("_alias" if ALIASES else "") + ("_nat" if NATIONAL else "")
ISO2 = {"AUT": "AT", "BEL": "BE", "BGR": "BG", "HRV": "HR", "CYP": "CY", "CZE": "CZ", "DNK": "DK", "EST": "EE", "FIN": "FI",
        "FRA": "FR", "DEU": "DE", "GRC": "GR", "HUN": "HU", "ISL": "IS", "IRL": "IE", "ITA": "IT", "LVA": "LV", "LTU": "LT",
        "LUX": "LU", "MLT": "MT", "NLD": "NL", "NOR": "NO", "POL": "PL", "PRT": "PT", "ROU": "RO", "SVK": "SK", "SVN": "SI",
        "ESP": "ES", "SWE": "SE", "CHE": "CH", "GBR": "GB", "LIE": "LI", "MNE": "ME", "SRB": "RS", "MKD": "MK"}
ISO3 = {v: k for k, v in ISO2.items()}


def alias_map():
    if not ALIASES:
        return None
    a = pd.read_parquet(BP / "data" / "buyer_alias.parquet")
    to3 = lambda k: ISO3.get(k.split("|", 1)[0], k.split("|", 1)[0]) + "|" + k.split("|", 1)[1]
    return dict(zip(a.key.map(to3), a.cluster.map(to3)))

CPV_UNITS = {"45215142": "icu", "45215143": "imaging", "45215145": "imaging", "45215146": "lab", "45215148": "cardio"}
ML = {  # multilingual title keywords (en, de, fr, es, pl, sv) on top of fe.UNITS (it, fi)
    "icu": r"intensiv|\bicu\b|réanimation|reanimation|cuidados intensivos|\buci\b|oiom|intensywnej",
    "or": r"operating theat|op-saal|operationssaal|op-bereich|bloc opératoire|quirófano|blok operacyjn|operationsavdeln|operation",
    "er": r"emergency|notaufnahme|notfall|urgences|urgencias|\bsor\b|akutmottagning|ratunkow",
    "imaging": r"radiolog|imaging|imagerie|\bmri\b|\bmrt\b|\bct\b|scanner|röntgen|rezonans|tomograf",
    "birth": r"maternity|geburt|kreißsaal|maternité|obstétri|paritorio|porodow|förlossning|neonat",
    "psych": r"psychiatr|psykiatr|salud mental|santé mentale",
    "ward": r"\bward\b|station|bettenhaus|pavillon|planta de hospitaliz|oddział|vårdavdeln",
    "rsa": r"nursing home|care home|pflegeheim|altenheim|seniorenheim|ehpad|residencia|dom pomocy|äldreboende|vård- och omsorgsboende",
    "outpatient": r"health cent|primary care|ärztehaus|centre de santé|centro de salud|przychodni|vårdcentral",
    "new_hospital": r"new hospital|neubau.*(klinik|krankenhaus)|krankenhausneubau|nouvel hôpital|nuevo hospital|nowy szpital|nytt sjukhus",
}
WORK = [("maintain", r"wartung|maintenance|entretien|mantenimiento|konserwac|underhåll|huolto|manutenz|kunnossapi"),
        ("renovate", r"sanierung|umbau|renovat|refurbish|réhabilit|rénovation|reforma|modernizac|modernis|przebudow|remont|"
                     r"ombyggnad|peruskorja|saneera|ristruttur|adeguamento|instandsetz"),
        ("expand", r"erweiterung|extension|ampliaci|rozbudow|tillbyggnad|laajennu|ampliamento|anbau|zubau|agrandissement"),
        ("new", r"neubau|new build|construction of (a )?new|nouveau|nouvel|nuevo|nueva|nowy|nowego|budowa|nybygg|"
                r"uudisrakennu|nuovo|nuova|construction d|neuerrichtung|errichtung")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm_name(s):
    if not isinstance(s, str):
        return None
    s = unicodedata.normalize("NFKD", s.replace("&quot;", '"').replace("&amp;", "&"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip() or None


def first(v):
    return (v[0] if isinstance(v, list) and v else v) if v is not None else None


def tdate(s):
    return pd.to_datetime(str(s)[:10], errors="coerce") if s else pd.NaT


def med_events():
    out = []
    for x in read_jsonl(RAW / "ted_buyer" / "ted_med_*.jsonl"):
        if not str(x.get("notice-type", "")).startswith("cn"):
            continue
        b = norm_name(first(x.get("buyer-name")))
        c = first(x.get("buyer-country"))
        if not b or not c:
            continue
        gs = {("3300" if str(v)[:8] == "33000000" else str(v)[:4]) for v in (x.get("classification-cpv") or [])
              if str(v).startswith("331") or str(v)[:8] == "33000000"}
        d = str(x.get("publication-date", ""))[:10]
        for g in gs:
            out.append((f"{c}|{b}", g, d, x.get("publication-number")))
    e = pd.DataFrame(out, columns=["owner", "group", "date", "pub"])
    am = alias_map()
    if am:
        e["owner"] = e.owner.map(lambda k: am.get(k, k))
    e = e.drop_duplicates(["owner", "group", "pub"])
    e["date"] = pd.to_datetime(e.date, errors="coerce")
    return e


def projects():
    rows = []
    for x in read_jsonl(RAW / "ted_inst" / "ted_inst_*.jsonl"):
        cp = [str(v)[:8] for v in (x.get("classification-cpv") or [])]
        if not any(v.startswith("45215") for v in cp):
            continue
        nt = str(x.get("notice-type", ""))
        if not (nt.startswith("cn") or nt.startswith("pin")):
            continue
        b, c = norm_name(first(x.get("buyer-name"))), first(x.get("buyer-country"))
        if not b or not c:
            continue
        title = " ".join(str(t) for t in (x.get("title-proc") or [])) if isinstance(x.get("title-proc"), list) else str(x.get("title-proc") or "")
        ends = [tdate(v) for v in (x.get("contract-duration-end-date-lot") or [])]
        ends = [v for v in ends if pd.notna(v)]
        val = pd.to_numeric(first(x.get("tender-value")), errors="coerce")
        rows.append({"owner": f"{c}|{b}", "country": c, "buyer": first(x.get("buyer-name")), "title": title,
                     "date": tdate(x.get("publication-date")), "cpv": cp, "pub": x.get("publication-number"),
                     "value": val, "end": max(ends) if ends else pd.NaT, "activity": str(first(x.get("main-activity")) or "")})
    if NATIONAL:
        import gzip, glob
        for f in sorted(glob.glob(str(BP / "data_raw" / "opentender_construction" / "*_*.jsonl.gz"))):
            cc = pathlib.Path(f).name.split("_")[0]
            try:
                with gzip.open(f, "rt") as fh:
                    for line in fh:
                        x = json.loads(line)
                        if x.get("source") == "ted":           # TED copies are already in ted_inst
                            continue
                        b = norm_name(x.get("buyer_name"))
                        if not b:
                            continue
                        c3 = ISO3.get(cc, cc)
                        rows.append({"owner": f"{c3}|{b}", "country": c3, "buyer": x.get("buyer_name"), "title": x.get("title") or "",
                                     "date": pd.to_datetime(x.get("date") or None, errors="coerce"), "cpv": x.get("cpvs") or [],
                                     "pub": x.get("ocid"), "value": pd.to_numeric(x.get("value"), errors="coerce"), "end": pd.NaT,
                                     "activity": "health" if any(v.startswith("452151") for v in (x.get("cpvs") or [])) else "",
                                     "src": "national"})
            except (EOFError, OSError):
                continue
    d = pd.DataFrame(rows).dropna(subset=["date"])
    am = alias_map()
    if am:
        d["owner"] = d.owner.map(lambda k: am.get(k, k))
    d["key"] = d.title.str.lower().str.replace(r"[^a-zà-ÿåäöæøœß ]", " ", regex=True).str.split().str[:12].str.join(" ")
    d = d.sort_values("date")
    g = d.groupby(["owner", "key"], sort=False).agg(
        country=("country", "first"), buyer=("buyer", "first"), title=("title", "first"), cutoff=("date", "min"),
        cpv=("cpv", lambda s: sorted({v for l in s for v in l})), value=("value", "max"), end=("end", "max"),
        activity=("activity", "first"), pubs=("pub", list)).reset_index()
    return g


def features(p):
    t = p.title.fillna("").str.lower()
    f = pd.DataFrame({"pid": np.arange(len(p)), "owner": p.owner, "country": p.country, "cutoff": p.cutoff})
    hosp = p.cpv.apply(lambda c: any(v.startswith("452151") for v in c))
    care = p.cpv.apply(lambda c: any(v.startswith("4521521") for v in c))
    f["P_facility"] = np.where(hosp, "hospital", np.where(care, "rsa", np.where(p.activity.eq("health"), "other_health", "other")))
    w = pd.Series("other", index=p.index)
    for name, rx in reversed(WORK):            # first match in WORK order wins
        w[t.str.contains(rx, regex=True)] = name
    f["P_work"] = w.values
    f["P_log_cost"] = np.log1p(pd.to_numeric(p.value, errors="coerce").where(lambda v: v > 0)).astype("float32")
    f["P_year"] = p.cutoff.dt.year
    f["P_text_len"] = t.str.len().astype("float32")
    f["P_planned_months"] = ((p.end - p.cutoff).dt.days / 30.44).where(lambda v: (v > 0) & (v < 240)).astype("float32")
    for u, (it, fi) in fe.UNITS.items():
        rx = "|".join(r for r in (it, fi, ML.get(u)) if r)
        f[f"U_{u}"] = t.str.contains(rx, regex=True).astype("int8")
    for code, u in CPV_UNITS.items():
        f[f"U_{u}"] = (f[f"U_{u}"] | p.cpv.apply(lambda c: code in c)).astype("int8")
    newhosp = (f.P_facility == "hospital") & (f.P_work.isin(["new", "expand"]) | f.U_new_hospital.eq(1))
    fin, ita = p.country.eq("FIN"), p.country.eq("ITA")
    laaja = p.buyer.fillna("").str.contains(fe.FI_LAAJA_REGIONS)
    f["law_set"] = np.select([newhosp & fin & laaja, newhosp & fin, newhosp & ita], [2, 3, 1], 0).astype("int8")
    return f


PRM = dict(objective="binary:logistic", eval_metric="aucpr", max_depth=6, eta=0.05, subsample=0.8,
           colsample_bytree=0.8, min_child_weight=10, tree_method="hist", nthread=3, seed=SEED)
CATS = ["group", "P_facility", "P_work"]


def to_x(df, cols, cats):
    X = df[cols].copy()
    for c in cols:
        if c in cats:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


def metrics(y, s, quiet=None):
    k = max(1, int(len(s) * 0.05))
    r = {"rows": int(len(y)), "base_rate": round(float(y.mean()), 4), "auc": round(roc_auc_score(y, s), 4),
         "avg_precision": round(average_precision_score(y, s), 4),
         "precision_top5pct": round(float(y[np.argsort(-s)[:k]].mean()), 4)}
    for thr in (0.8, 0.9):
        m = s >= thr
        if m.sum() >= 20:
            r[f"precision_at_p{int(thr*100)}"] = round(float(y[m].mean()), 4); r[f"share_at_p{int(thr*100)}"] = round(float(m.mean()), 4)
    if quiet is not None and quiet.sum() > 50 and 0 < y[quiet].sum() < quiet.sum():
        r.update(quiet_rows=int(quiet.sum()), quiet_base_rate=round(float(y[quiet].mean()), 4),
                 quiet_auc=round(roc_auc_score(y[quiet], s[quiet]), 4),
                 quiet_avg_precision=round(average_precision_score(y[quiet], s[quiet]), 4))
    return r


def main():
    ev = med_events(); log("medtech calls (buyer x group x notice)", len(ev))
    p = projects(); log("construction projects", len(p), p.country.value_counts().head(8).to_dict())
    f = features(p)
    rows = f.loc[f.index.repeat(len(fe.GROUPS))].reset_index(drop=True)
    rows["group"] = fe.GROUPS * len(f)
    rows = fe.clock(rows, ev[["owner", "group", "date"]])
    key = [rows.country, rows.group, rows.cutoff.dt.year]
    for c in fe.COUNT_COLS:
        rows[c + "_pct"] = rows.groupby(key)[c].rank(pct=True).astype("float32")
    rows = fe.add_rules(rows, "law_set")
    rows["y_might"] = (rows.next_m <= H).astype("int8")
    rows["observable"] = rows.cutoff <= END - pd.DateOffset(months=H)
    rng = np.random.default_rng(SEED)
    for i in range(5):
        rows[f"placebo_{i}"] = rng.normal(size=len(f))[rows.pid.to_numpy()].astype("float32")
    # only buyers that are medtech buyers at all (some medtech call ever, before or after): others cannot be predicted
    known = set(ev.owner)
    rows = rows[rows.owner.isin(known)].reset_index(drop=True)
    log("rows", len(rows), "projects", rows.pid.nunique(), "positives", int(rows.y_might.sum()))

    cols = [c for c in fe.TRANSFER if c in rows.columns] + ["P_planned_months"]
    cats = {c: sorted(rows[c].astype(str).unique()) for c in CATS}
    ob = rows[rows.observable & rows.country.ne("FIN")]
    cut = ob.drop_duplicates("pid").sort_values("cutoff").cutoff
    t70, t85 = cut.iloc[int(len(cut) * .70)], cut.iloc[int(len(cut) * .85)]
    sp = np.where(rows.cutoff < t70, "train", np.where(rows.cutoff < t85, "val", "test"))
    rows["split"] = np.where(rows.country.eq("FIN"), "finland", np.where(rows.observable, sp, "unobserved"))
    met = {"split_dates": {"train": f"..{t70.date()}", "val": f"{t70.date()}..{t85.date()}", "test": f"{t85.date()}..{(END - pd.DateOffset(months=H)).date()}"},
           "rows": {s: int((rows.split == s).sum()) for s in ("train", "val", "test", "finland", "unobserved")},
           "projects": int(rows.pid.nunique()), "countries": int(rows.country.nunique())}
    tr, va, te = (rows[rows.split == s] for s in ("train", "val", "test"))
    fin = rows[(rows.split == "finland") & rows.observable]

    def fit(c, y="y_might", prm=PRM, a=tr, b=va):
        return xgb.train(prm, xgb.DMatrix(to_x(a, c, cats), a[y], enable_categorical=True), 3000,
                         evals=[(xgb.DMatrix(to_x(b, c, cats), b[y], enable_categorical=True), "val")],
                         early_stopping_rounds=150, verbose_eval=False)

    def pr(m, d, c):
        return m.predict(xgb.DMatrix(to_x(d, c, cats), enable_categorical=True), iteration_range=(0, m.best_iteration + 1))

    m = fit(cols)
    m.save_model(MOD / f"eu_might{SUFFIX}.json")
    for name, d in (("test", te), ("finland_holdout", fin)):
        y, q = d.y_might.to_numpy(), d.A_quiet.to_numpy() == 1
        base = d.group.map(tr.groupby("group").y_might.mean()).to_numpy()
        met[name] = {"model": metrics(y, pr(m, d, cols), q), "baseline_group_rate": metrics(y, base, q),
                     "baseline_frequency": metrics(y, d.A_calls_3y.fillna(0).to_numpy() - 0.001 * d.A_months_since_call.fillna(999).to_numpy(), q),
                     "baseline_rules": metrics(y, d.R_any_required.to_numpy() + 0.5 * base, q)}
        log(name, json.dumps(met[name]["model"]), "| freq auc", met[name]["baseline_frequency"]["auc"])
    pc = cols + [f"placebo_{i}" for i in range(5)]
    met["test"]["plus_placebo"] = metrics(te.y_might.to_numpy(), pr(fit(pc), te, pc))
    abl = {}
    for fam in ("P", "U", "R", "A"):
        keep = [c for c in cols if not c.startswith(fam + "_")]
        s = metrics(te.y_might.to_numpy(), pr(fit(keep), te, keep))
        abl[f"without_{fam}"] = {"auc": s["auc"], "avg_precision": s["avg_precision"],
                                 "loss_ap": round(met["test"]["model"]["avg_precision"] - s["avg_precision"], 4)}
    met["test"]["ablation"] = abl
    log("ablation", abl)

    # timing given a call: point (AFT) + 80% interval (quantile 0.1 / 0.9)
    e = rows[rows.y_might == 1]
    etr, eva, ete, efi = (e[e.split == s] for s in ("train", "val", "test")), None, None, None
    etr, eva, ete = (e[e.split == s] for s in ("train", "val", "test"))
    efi = e[(e.split == "finland") & e.observable]
    qprm = dict(objective="reg:quantileerror", quantile_alpha=np.array([0.1, 0.5, 0.9]), max_depth=5, eta=0.05,
                subsample=0.8, colsample_bytree=0.8, tree_method="hist", nthread=3, seed=SEED)
    dq = lambda d: xgb.DMatrix(to_x(d, cols, cats), d.next_m.to_numpy(), enable_categorical=True)
    qm = xgb.train(qprm, dq(etr), 3000, evals=[(dq(eva), "val")], early_stopping_rounds=150, verbose_eval=False)
    qm.save_model(MOD / f"eu_timing_quantiles{SUFFIX}.json")
    qv0 = qm.predict(dq(eva), iteration_range=(0, qm.best_iteration + 1)); tv0 = eva.next_m.to_numpy()
    sc0 = np.maximum(qv0[:, 0] - tv0, tv0 - qv0[:, 2])
    (MOD / f"eu_model_meta{SUFFIX}.json").write_text(json.dumps({
        "cols": cols, "cats": cats, "horizon": H, "quantiles": [0.1, 0.5, 0.9],
        "calibration_widen_months": {"80": float(np.quantile(sc0, 0.8)), "90": float(np.quantile(sc0, 0.9))},
        "might_best_iteration": int(m.best_iteration), "timing_best_iteration": int(qm.best_iteration),
        "group_rate_train": tr.groupby("group").y_might.mean().round(4).to_dict()}, ensure_ascii=False))
    for name, d in (("test", ete), ("finland_holdout", efi)):
        if len(d) < 20:
            continue
        q = qm.predict(dq(d), iteration_range=(0, qm.best_iteration + 1))
        t = d.next_m.to_numpy()
        med = np.median(etr.next_m)
        met[f"timing_{name}"] = {"events": int(len(d)), "median_abs_err_months": round(float(np.median(np.abs(q[:, 1] - t))), 2),
                                 "baseline_median_abs_err_months": round(float(np.median(np.abs(med - t))), 2),
                                 "within_3m": round(float((np.abs(q[:, 1] - t) <= 3).mean()), 3),
                                 "within_6m": round(float((np.abs(q[:, 1] - t) <= 6).mean()), 3),
                                 "baseline_within_6m": round(float((np.abs(med - t) <= 6).mean()), 3),
                                 "interval80_coverage": round(float(((t >= q[:, 0]) & (t <= q[:, 2])).mean()), 3),
                                 "interval80_median_width_months": round(float(np.median(q[:, 2] - q[:, 0])), 1)}
        qv = qm.predict(dq(eva), iteration_range=(0, qm.best_iteration + 1)); tv = eva.next_m.to_numpy()
        sc = np.maximum(qv[:, 0] - tv, tv - qv[:, 2])
        for lvl in (0.8, 0.9):
            Q = float(np.quantile(sc, lvl)); lo, hi = q[:, 0] - Q, q[:, 2] + Q
            met[f"timing_{name}"][f"calibrated{int(lvl*100)}_coverage"] = round(float(((t >= lo) & (t <= hi)).mean()), 3)
            met[f"timing_{name}"][f"calibrated{int(lvl*100)}_median_width_months"] = round(float(np.median(hi - lo)), 1)
        log("timing", name, met[f"timing_{name}"])
    imp = m.get_score(importance_type="gain")
    met["top_features_gain"] = dict(sorted(((k, round(v, 1)) for k, v in imp.items()), key=lambda t: -t[1])[:15])
    (RES / f"eu_chain_metrics{SUFFIX}.json").write_text(json.dumps(met, indent=1, ensure_ascii=False, default=str))
    out = rows[rows.country.eq("FIN")].assign(p_might=pr(m, rows[rows.country.eq("FIN")], cols))
    pf = p.set_index(p.index)
    out = out.join(pf[["buyer", "title", "pubs"]], on="pid")
    out[["pid", "buyer", "title", "cutoff", "group", "p_might", "y_might", "next_m", "observable", "P_facility", "P_work",
         "R_any_required", "A_calls_3y", "pubs"]].to_csv(RES / f"eu_chain_finland{SUFFIX}.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
