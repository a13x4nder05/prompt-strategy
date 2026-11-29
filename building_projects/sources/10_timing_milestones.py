"""Italy: when does the medtech tender come? Timing anchored on construction milestones (ANAC open data).

Milestones per works contract (CIG), joined to the health project's CUP through ANAC's CIG<->CUP table:
  design approval (avvio-contratto DATA_APPR_PROG_ESE), works start (data_inizio_effettiva, else first delivery
  record), planned end (data_termine_contrattuale, set in the contract, so known at works start), actual end
  (fine-contratto data_effettiva_ultimazione), handover/testing (collaudo data_cert_collaudo / data_regolare_esec).
Events: the first medtech contract (CIG, CPV 331*/33000000) that carries the CUP, per CPV group.

A. Which anchor makes the timing predictable: lag spread (IQR, share within +-6 months of the median) from the
   CUP date, design approval, works start, planned end, actual end.
B. Models in the same manner as 07_train_v2 (time-ordered 70/15/15 split, XGBoost, baselines, ablation).
   Cutoff = works start (construction has begun; nothing after it is used except the planned end in the contract).
   whether  a CUP-linked medtech contract in the group within 48 months after works start
   when     months from works start to that contract, given one: median + 80% interval (quantiles 0.1 / 0.9),
            with and without the milestone features
Outputs: results/timing_milestones_metrics.json, results/timing_anchor_lags.csv, models/it_timing_*.json
Usage: python sources/10_timing_milestones.py
"""
import json, pathlib, sys, time, zipfile
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
BP = HERE.parent
sys.path.insert(0, str(BP))
import fe  # noqa: E402

DATA, RES, MOD, RAW = BP / "data", BP / "results", BP / "models", BP / "data_raw"
H = 48
SEED = 0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def anac(name, cols):
    with zipfile.ZipFile(RAW / "anac" / f"{name}_csv.zip") as z:
        return pd.read_csv(z.open(z.namelist()[0]), sep=";", dtype=str, usecols=lambda c: c in cols)


def to_dt(s):
    return pd.to_datetime(s, errors="coerce", format="mixed")


def main():
    p = pd.read_parquet(DATA / "opencup_health.parquet")
    p = p[p.kind == "health_building"].copy()
    p["cup_date"] = pd.to_datetime(p.DATA_GENERAZIONE_CUP, format="%d-%b-%Y", errors="coerce")
    with zipfile.ZipFile(RAW / "anac_cup_csv.zip") as zz:
        link = pd.read_csv(zz.open(zz.namelist()[0]), sep=";", dtype=str)
    link.columns = [c.strip().upper() for c in link.columns]
    link = link[link.CUP.isin(set(p.CUP))].rename(columns={"CIG": "cig", "CUP": "CUP"})
    log("health CUPs", len(p), "CIG links", len(link))

    av = anac("avvio-contratto", {"cig", "data_inizio_effettiva", "data_verbale_prima_consegna", "data_verbale_consegna_definitiva",
                                  "data_termine_contrattuale", "DATA_APPR_PROG_ESE", "data_stipula_contratto"})
    av = av[av.cig.isin(set(link.cig))]
    for c in av.columns[1:]:
        av[c] = to_dt(av[c])
    av["start"] = av.data_inizio_effettiva.fillna(av.data_verbale_prima_consegna).fillna(av.data_verbale_consegna_definitiva)
    fi = anac("fine-contratto", {"cig", "data_effettiva_ultimazione"}); fi = fi[fi.cig.isin(set(link.cig))]
    fi["actual_end"] = to_dt(fi.data_effettiva_ultimazione)
    co = anac("collaudo", {"cig", "data_cert_collaudo", "data_regolare_esec", "data_collaudo_stat"}); co = co[co.cig.isin(set(link.cig))]
    co["handover"] = to_dt(co.data_cert_collaudo).fillna(to_dt(co.data_regolare_esec)).fillna(to_dt(co.data_collaudo_stat))
    med = pd.read_parquet(DATA / "it_med_contracts.parquet")
    medset = set(med.CIG)
    w = link[~link.cig.isin(medset)]                                   # works / services CIGs of the project
    ms = (w.merge(av, on="cig", how="left").merge(fi[["cig", "actual_end"]], on="cig", how="left")
          .merge(co[["cig", "handover"]], on="cig", how="left"))
    m = ms.groupby("CUP").agg(design_appr=("DATA_APPR_PROG_ESE", "min"), works_start=("start", "min"),
                              planned_end=("data_termine_contrattuale", "max"), actual_end=("actual_end", "max"),
                              handover=("handover", "max"), n_works_cigs=("cig", "nunique"))
    p = p.join(m, on="CUP")
    p.loc[p.works_start.notna(), ["CUP", "cup_date", "design_appr", "works_start", "planned_end", "actual_end", "handover",
                                  "n_works_cigs"]].to_csv(RES / "it_cup_milestones.csv", index=False)
    log("CUPs with works start", int(p.works_start.notna().sum()), "planned end", int(p.planned_end.notna().sum()),
        "actual end", int(p.actual_end.notna().sum()))

    ev = link.merge(med[["CIG", "date", "group"]].rename(columns={"CIG": "cig"}), on="cig")
    ev = ev.groupby(["CUP", "group"]).date.min().rename("ev_date").reset_index()
    data_end = med.date.max()

    # A. lag spread by anchor
    a = ev.merge(p[["CUP", "cup_date", "design_appr", "works_start", "planned_end", "actual_end", "handover"]], on="CUP")
    lag_rows = []
    for anc in ("cup_date", "design_appr", "works_start", "planned_end", "actual_end", "handover"):
        l = ((a.ev_date - a[anc]).dt.days / 30.44).dropna()
        l = l[l.between(-60, 120)]
        if len(l) < 30:
            continue
        med_l = l.median()
        lag_rows.append({"anchor": anc, "events": len(l), "q10": round(l.quantile(.1), 1), "q25": round(l.quantile(.25), 1),
                         "median": round(med_l, 1), "q75": round(l.quantile(.75), 1), "q90": round(l.quantile(.9), 1),
                         "iqr": round(l.quantile(.75) - l.quantile(.25), 1),
                         "within_6m_of_median": round(float((np.abs(l - med_l) <= 6).mean()), 3),
                         "share_after_anchor": round(float((l >= 0).mean()), 3)})
    lag = pd.DataFrame(lag_rows)
    lag.to_csv(RES / "timing_anchor_lags.csv", index=False)
    log("\n" + lag.to_string(index=False))

    # B. models at cutoff = works start
    q = p[p.works_start.notna() & (p.works_start >= "2018-01-01")].reset_index(drop=True)
    txt = q.DESCRIZIONE_INTERVENTO.fillna("") + " " + q.DESCRIZIONE_SINTETICA_CUP.fillna("") + " " + q.STRUTTURA_INFRASTRUTTURA.fillna("")
    f = pd.DataFrame({"CUP": q.CUP, "owner": q.owner_id, "cutoff": q.works_start})
    f["P_facility"] = q.CODICE_CATEGORIA_INTERVENTO.fillna("").astype(str).map(fe.FACILITY_IT).fillna("other_health")
    f["P_work"] = q.TIPOLOGIA_INTERVENTO.map(fe.work_type_it)
    f["P_log_cost"] = np.log1p(pd.to_numeric(q.COSTO_PROGETTO, errors="coerce")).astype("float32")
    f["P_year"] = q.works_start.dt.year
    f["P_text_len"] = txt.str.len().astype("float32")
    f = pd.concat([f, fe.unit_flags(txt, "it")], axis=1)
    f["IT_funding"] = q.COPERTURA_FINANZIARIA.fillna("NA").astype(str)
    f["IT_region"] = q.REGIONE.fillna("NA").astype(str)
    newhosp = (f.P_facility == "hospital") & (f.P_work.isin(["new", "expand"]) | f.U_new_hospital.eq(1))
    f["law_set"] = np.where(newhosp, 1, 0).astype("int8")
    # milestone features (all known at works start)
    f["M_months_cup_to_start"] = ((q.works_start - q.cup_date).dt.days / 30.44).astype("float32")
    f["M_months_design_to_start"] = ((q.works_start - q.design_appr).dt.days / 30.44).astype("float32")
    f["M_planned_duration"] = ((q.planned_end - q.works_start).dt.days / 30.44).where(lambda v: v.between(0, 240)).astype("float32")
    f["M_n_works_cigs"] = q.n_works_cigs.astype("float32")
    f["planned_end"] = q.planned_end
    tender = pd.read_parquet(DATA / "it_med_contracts.parquet")
    tender = tender[(tender.kind == "cn-standard") & (tender.value >= 60_000)].drop_duplicates(["owner", "proc", "group"])
    rows = f.loc[f.index.repeat(len(fe.GROUPS))].reset_index(drop=True)
    rows["group"] = fe.GROUPS * len(f)
    rows = fe.normalize_counts(fe.clock(rows, tender[["owner", "group", "date"]]))
    rows = fe.add_rules(rows, "law_set")
    rows = rows.merge(ev, on=["CUP", "group"], how="left")
    rows["lag"] = ((rows.ev_date - rows.cutoff).dt.days / 30.44).astype("float32")
    rows["y"] = rows.lag.between(0, H).astype("int8")
    rows["observable"] = rows.cutoff <= data_end - pd.DateOffset(months=H)
    log("rows", len(rows), "projects", rows.CUP.nunique(), "events after start within H", int(rows.y.sum()),
        "events before start", int((rows.lag < 0).sum()))

    base_cols = [c for c in fe.TRANSFER if c in rows.columns] + ["IT_funding", "IT_region"]
    mcols = [c for c in rows.columns if c.startswith("M_")]
    # lag relative to the planned end in the contract (known at works start); falls back to start + median duration
    pe = rows.planned_end.fillna(rows.cutoff + pd.to_timedelta(30.44 * np.nanmedian(rows.M_planned_duration), unit="D"))
    rows["pe_offset"] = ((pe - rows.cutoff).dt.days / 30.44).astype("float32")
    rows["lag_pe"] = rows.lag - rows.pe_offset
    cats = {c: sorted(rows[c].astype(str).unique()) for c in ["group", "P_facility", "P_work", "IT_funding", "IT_region"]}

    def to_x(d, cols):
        X = d[cols].copy()
        for c in cols:
            if c in cats:
                X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
        return X

    def split(d, by="cutoff"):
        u = d.drop_duplicates("CUP").sort_values(by)[by]
        t70, t85 = u.iloc[int(len(u) * .70)], u.iloc[int(len(u) * .85)]
        return d[d[by] < t70], d[(d[by] >= t70) & (d[by] < t85)], d[d[by] >= t85], (t70, t85)

    met = {"anchor_lags": lag_rows}
    ob = rows[rows.observable]
    tr, va, te, (t70, t85) = split(ob)
    met["whether_split"] = {"train": f"..{t70.date()}", "val": f"{t70.date()}..{t85.date()}", "test": f"{t85.date()}..", "rows": [len(tr), len(va), len(te)]}
    prm = dict(objective="binary:logistic", eval_metric="aucpr", max_depth=5, eta=0.05, subsample=0.8, colsample_bytree=0.8,
               min_child_weight=5, tree_method="hist", nthread=2, seed=SEED)
    for name, cols in (("with_milestones", base_cols + mcols), ("without_milestones", base_cols)):
        b = xgb.train(prm, xgb.DMatrix(to_x(tr, cols), tr.y, enable_categorical=True), 3000,
                      evals=[(xgb.DMatrix(to_x(va, cols), va.y, enable_categorical=True), "val")], early_stopping_rounds=150, verbose_eval=False)
        s = b.predict(xgb.DMatrix(to_x(te, cols), enable_categorical=True), iteration_range=(0, b.best_iteration + 1))
        y = te.y.to_numpy(); k = max(1, int(len(s) * .05))
        met[f"whether_{name}"] = {"base_rate": round(float(y.mean()), 4), "auc": round(roc_auc_score(y, s), 4),
                                  "avg_precision": round(average_precision_score(y, s), 4),
                                  "precision_top5pct": round(float(y[np.argsort(-s)[:k]].mean()), 4)}
        if name == "with_milestones":
            b.save_model(MOD / "it_timing_whether.json")
        log("whether", name, met[f"whether_{name}"])

    # when: events after start within H, only projects whose whole window is observed (no truncation bias);
    # targets: months after works start, or months relative to the planned end (prediction mapped back to a date)
    e = rows[rows.observable & rows.lag.between(0, H)]
    etr, eva, ete, (e70, e85) = split(e)
    qprm = dict(objective="reg:quantileerror", quantile_alpha=np.array([0.1, 0.25, 0.5, 0.75, 0.9]), max_depth=5, eta=0.05,
                subsample=0.8, colsample_bytree=0.8, tree_method="hist", nthread=2, seed=SEED)
    for name, cols, tgt in (("from_start_with_milestones", base_cols + mcols, "lag"), ("from_start_without_milestones", base_cols, "lag"),
                            ("from_planned_end", base_cols + mcols, "lag_pe")):
        dq = lambda d: xgb.DMatrix(to_x(d, cols), d[tgt].to_numpy(), enable_categorical=True)
        qm = xgb.train(qprm, dq(etr), 3000, evals=[(dq(eva), "val")], early_stopping_rounds=150, verbose_eval=False)
        qq = qm.predict(dq(ete), iteration_range=(0, qm.best_iteration + 1))
        off = ete.pe_offset.to_numpy() if tgt == "lag_pe" else 0
        qq = qq + (off[:, None] if tgt == "lag_pe" else 0)            # back to months after works start
        t = ete.lag.to_numpy()
        base = np.median(etr.lag) if tgt == "lag" else np.median(etr.lag_pe) + off
        err = np.abs(qq[:, 2] - t)
        met[f"when_{name}"] = {"train_events": len(etr), "test_events": len(ete), "split": f"test starts {e85.date()}",
                               "median_abs_err_months": round(float(np.median(err)), 2),
                               "baseline_median_abs_err_months": round(float(np.median(np.abs(base - t))), 2),
                               "within_3m": round(float((err <= 3).mean()), 3), "within_6m": round(float((err <= 6).mean()), 3),
                               "within_12m": round(float((err <= 12).mean()), 3),
                               "baseline_within_6m": round(float((np.abs(base - t) <= 6).mean()), 3),
                               "interval50_coverage": round(float(((t >= qq[:, 1]) & (t <= qq[:, 3])).mean()), 3),
                               "interval80_coverage": round(float(((t >= qq[:, 0]) & (t <= qq[:, 4])).mean()), 3),
                               "interval80_median_width_months": round(float(np.median(qq[:, 4] - qq[:, 0])), 1)}
        # conformal calibration on the validation split (CQR): widen the 80% / 90% bands until they hold there
        qv = qm.predict(dq(eva), iteration_range=(0, qm.best_iteration + 1)) + ((eva.pe_offset.to_numpy()[:, None]) if tgt == "lag_pe" else 0)
        tv = eva.lag.to_numpy()
        sc = np.maximum(qv[:, 0] - tv, tv - qv[:, 4])
        for lvl in (0.8, 0.9):
            Q = float(np.quantile(sc, lvl))
            lo, hi = qq[:, 0] - Q, qq[:, 4] + Q
            met[f"when_{name}"][f"calibrated{int(lvl*100)}_coverage"] = round(float(((t >= lo) & (t <= hi)).mean()), 3)
            met[f"when_{name}"][f"calibrated{int(lvl*100)}_median_width_months"] = round(float(np.median(hi - lo)), 1)
            met[f"when_{name}"][f"calibrated{int(lvl*100)}_widen_months"] = round(Q, 1)
        qm.save_model(MOD / f"it_timing_when_{name}.json")
        log("when", name, met[f"when_{name}"])
    (RES / "timing_milestones_metrics.json").write_text(json.dumps(met, indent=1, default=str))
    log("done")


if __name__ == "__main__":
    main()
