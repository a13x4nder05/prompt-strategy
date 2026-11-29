"""Building projects v2: wider signals, more Italian projects, strict time split 70/15/15, two labels.

Rows: Italian CUP (health buildings + works/equipment CUPs of health-authority buyers, 2018+) x 11 medtech CPV groups.
Cutoff = CUP generation date (the decision, before construction). Features only from data before the cutoff (fe.py).
Labels within H = 36 months after the cutoff:
  will   a medtech contract (CIG) that carries the project's CUP, in the group
  might  the owner opens its own medtech tender procedure in the group (not a call-off, value >= 60k EUR,
         one per ANAC procedure); this is the label that can be checked in Finland (Hilma has no project link)
Split: projects observable for 36 months, ordered by cutoff: first 70% train, next 15% validation (early
stopping), last 15% test. Models:
  full      transferable + Italy-only codes (all CUPs)
  transfer  transferable features only, works CUPs only (nature 03): the model applied to Finland
Baselines (as in first_iteration step 8): group base rate, frequency (owner's calls in the group in 3 years),
rules only. Checks: placebo columns, ablation by family, quiet pairs (no call in the group in the last 12 months).
Timing: XGBoost survival:aft on events, months from the cutoff, same split; MAE vs median baseline.

Outputs: models/v2_*.json, results/v2_metrics.json, results/v2_importance.csv
Usage: python 07_train_v2.py
"""
import json, pathlib, sys, time, zipfile
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "first_iteration" / "code"))
import fe  # noqa: E402
from jsonl_io import read_jsonl  # noqa: E402

DATA, RES, MOD, RAW = HERE / "data", HERE / "results", HERE / "models", HERE / "data_raw"
NAT = HERE.parent / "first_iteration" / "data_raw" / "national"
H = 36
SEED = 0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def contracts():
    out = DATA / "it_med_contracts.parquet"
    if out.exists():
        return pd.read_parquet(out)
    r = [(x["publication-number"][3:], x["publication-date"], x["notice-type"], (x.get("classification-cpv") or [""])[0][:4],
          str((x.get("buyer-identifier") or [""])[0]), (x.get("tender-value") or [None])[0], x.get("procedure-id"))
         for x in read_jsonl(NAT / "it_cig_*.jsonl")]
    d = pd.DataFrame(r, columns=["CIG", "date", "kind", "group", "owner", "value", "proc"]).drop_duplicates("CIG")
    d["date"] = pd.to_datetime(d.date, errors="coerce")
    d["owner"] = d.owner.str.replace(r"\D", "", regex=True).str[-11:]
    d["value"] = pd.to_numeric(d.value, errors="coerce").astype("float32")
    d.loc[~d.group.isin(fe.GROUPS), "group"] = "3310"
    d.to_parquet(out, index=False)
    return d


def projects():
    import os
    f = DATA / ("opencup_health.parquet" if os.environ.get("V2_SRC") == "health" else "opencup_wide.parquet")
    p = pd.read_parquet(f)
    p["cutoff"] = pd.to_datetime(p.DATA_GENERAZIONE_CUP, format="%d-%b-%Y", errors="coerce")
    p = p[(p.cutoff >= "2018-01-01")].drop_duplicates("CUP").reset_index(drop=True)
    txt = (p.DESCRIZIONE_INTERVENTO.fillna("") + " " + p.DESCRIZIONE_SINTETICA_CUP.fillna("") + " " +
           p.STRUTTURA_INFRASTRUTTURA.fillna(""))
    f = pd.DataFrame({"CUP": p.CUP, "owner": p.owner_id, "cutoff": p.cutoff})
    cat = p.CODICE_CATEGORIA_INTERVENTO.fillna("").astype(str)
    f["P_facility"] = np.where(p.kind == "health_building", cat.map(fe.FACILITY_IT).fillna("other_health"), "non_health")
    f["P_work"] = p.TIPOLOGIA_INTERVENTO.map(fe.work_type_it)
    f["P_log_cost"] = np.log1p(pd.to_numeric(p.COSTO_PROGETTO, errors="coerce")).astype("float32")
    f["P_year"] = p.cutoff.dt.year
    f["P_text_len"] = txt.str.len().astype("float32")
    f = pd.concat([f, fe.unit_flags(txt, "it")], axis=1)
    f["IT_nature"] = p.CODICE_NATURA_INTERVENTO.fillna("NA").astype(str)
    f["IT_type"] = p.CODICE_TIPO_INTERVENTO.fillna("NA").astype(str)
    f["IT_category"] = cat
    f["IT_funding"] = p.COPERTURA_FINANZIARIA.fillna("NA").astype(str)
    f["IT_region"] = p.REGIONE.fillna("NA").astype(str)
    f["IT_kind"] = p.kind.astype(str).str[:12]
    f["IT_pnrr"] = (txt + " " + p.STRUMENTO_PROGRAMMAZIONE.fillna("")).str.upper().str.contains(
        r"PNRR|M6C|MISSIONE 6|PIANO NAZIONALE DI RIPRESA").astype("int8")
    f["IT_master"] = p.CUP_MASTER.fillna("").astype(str).str.len().gt(0).astype("int8")
    # DM 70/2015: a new hospital building (category 111, new/expansion, or "nuovo ospedale") gets the DEA I unit set
    newhosp = (f.P_facility == "hospital") & (f.P_work.isin(["new", "expand"]) | f.U_new_hospital.eq(1))
    f["law_set"] = np.where(newhosp, 1, 0).astype("int8")
    for c in ["CUP", "owner", "P_facility", "P_work"] + [c for c in f.columns if c.startswith("IT_") and f[c].dtype == object]:
        f[c] = f[c].astype("category")
    return f


def metrics(y, s, quiet=None):
    k = max(1, int(len(s) * 0.01))
    top = y[np.argsort(-s)[:k]]
    r = {"rows": int(len(y)), "base_rate": round(float(y.mean()), 4), "auc": round(roc_auc_score(y, s), 4),
         "avg_precision": round(average_precision_score(y, s), 4), "precision_top1pct": round(float(top.mean()), 4)}
    if quiet is not None and quiet.sum() > 50 and 0 < y[quiet].sum() < quiet.sum():
        r.update(quiet_rows=int(quiet.sum()), quiet_base_rate=round(float(y[quiet].mean()), 4),
                 quiet_auc=round(roc_auc_score(y[quiet], s[quiet]), 4),
                 quiet_avg_precision=round(average_precision_score(y[quiet], s[quiet]), 4))
    return r


def to_x(df, cols, cats):
    X = df[cols].copy()
    for c in cols:
        if c in cats:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


PRM = dict(objective="binary:logistic", eval_metric="aucpr", max_depth=6, eta=0.1, max_bin=128, subsample=0.8,
           colsample_bytree=0.8, min_child_weight=10, tree_method="hist", nthread=3, seed=SEED)


def fit(tr, va, cols, y, cats):
    dtr = xgb.DMatrix(to_x(tr, cols, cats), tr[y], enable_categorical=True)
    dva = xgb.DMatrix(to_x(va, cols, cats), va[y], enable_categorical=True)
    return xgb.train(PRM, dtr, 800, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)


def pred(m, df, cols, cats):
    return m.predict(xgb.DMatrix(to_x(df, cols, cats), enable_categorical=True), iteration_range=(0, m.best_iteration + 1))


def main():
    med = contracts()
    data_end = med.date.max()
    log("medtech contracts", len(med), "data end", data_end.date())
    tender = med[(med.kind == "cn-standard") & (med.value >= 60_000)].sort_values("date")
    tender = tender.drop_duplicates(["owner", "proc", "group"])[["owner", "group", "date"]]
    log("tender-like procedures (events)", len(tender))

    proj = projects()
    log("projects", len(proj), proj.P_facility.value_counts().to_dict())
    with zipfile.ZipFile(RAW / "anac_cup_csv.zip") as zz:
        link = pd.read_csv(zz.open(zz.namelist()[0]), sep=";", dtype=str)
    link.columns = [c.strip().upper() for c in link.columns]
    link = link[link.CUP.isin(set(proj.CUP))]
    direct = link.merge(med[["CIG", "date", "group"]], on="CIG").groupby(["CUP", "group"]).date.min().rename("will_date")
    log("CUP-linked medtech contracts", len(direct))

    rows = proj.loc[proj.index.repeat(len(fe.GROUPS))].reset_index(drop=True)
    rows["group"] = pd.Categorical(fe.GROUPS * len(proj), categories=fe.GROUPS)
    del proj
    rows = rows.join(direct, on=["CUP", "group"])
    rows["will_m"] = ((rows.will_date - rows.cutoff).dt.days / 30.44).astype("float32")
    rows = fe.normalize_counts(fe.clock(rows, tender))
    rows = fe.add_rules(rows, "law_set")
    rows["y_will"] = rows.will_m.between(-1, H).astype("int8")
    rows["y_might"] = (rows.next_m <= H).astype("int8")
    rows["observable"] = rows.cutoff <= data_end - pd.DateOffset(months=H)
    rng = np.random.default_rng(SEED)
    pl = {c: rng.normal(size=rows.CUP.nunique()) for c in range(5)}
    codes = rows.CUP.astype("category").cat.codes.to_numpy()
    for i in range(5):
        rows[f"placebo_{i}"] = pl[i][codes].astype("float32")
    log("rows", len(rows), "will", int(rows.y_will.sum()), "might", int(rows.y_might.sum()))

    # time-ordered 70/15/15 split by project cutoff among observable projects
    ob = rows[rows.observable]
    cut = ob.drop_duplicates("CUP").sort_values("cutoff").cutoff
    t70, t85 = cut.iloc[int(len(cut) * .70)], cut.iloc[int(len(cut) * .85)]
    split = np.where(rows.cutoff < t70, "train", np.where(rows.cutoff < t85, "val", "test"))
    rows["split"] = np.where(rows.observable, split, "unobserved")
    met = {"split_dates": {"train": f"2018-01-01..{t70.date()}", "val": f"{t70.date()}..{t85.date()}",
                           "test": f"{t85.date()}..{(data_end - pd.DateOffset(months=H)).date()}"},
           "horizon_months": H, "rows": int(len(rows)), "projects": int(rows.CUP.nunique())}
    cats = {c: sorted(rows[c].astype(str).unique()) for c in fe.CATS}
    full = fe.TRANSFER + fe.IT_ONLY
    works = rows.IT_nature.eq("03")
    imp_all = []

    for y in ("y_might", "y_will"):
        for name, cols, sub in (("full", full, np.ones(len(rows), bool)), ("transfer", fe.TRANSFER, works.to_numpy())):
            tr, va, te = (rows[(rows.split == s) & sub] for s in ("train", "val", "test"))
            m = fit(tr, va, cols, y, cats)
            s = pred(m, te, cols, cats)
            yt, q = te[y].to_numpy(), te.A_quiet.to_numpy() == 1
            r = {"model": metrics(yt, s, q), "best_iter": int(m.best_iteration)}
            base = te.group.map(tr.groupby("group")[y].mean()).to_numpy()
            r["baseline_group_rate"] = metrics(yt, base, q)
            r["baseline_frequency"] = metrics(yt, te.A_calls_3y.fillna(0).to_numpy() - 0.001 * te.A_months_since_call.fillna(999).to_numpy(), q)
            r["baseline_rules"] = metrics(yt, te.R_any_required.to_numpy() + 0.5 * base + 0.01 * te.R_n_units.to_numpy(), q)
            r["by_group_auc"] = {g: round(roc_auc_score(yt[te.group == g], s[te.group == g]), 3)
                                 for g in fe.GROUPS if 0 < yt[te.group == g].sum() < (te.group == g).sum()}
            if name == "transfer":
                mp = fit(tr, va, cols + [f"placebo_{i}" for i in range(5)], y, cats)
                r["plus_placebo"] = metrics(yt, pred(mp, te, cols + [f"placebo_{i}" for i in range(5)], cats), q)
                abl = {}
                for fam, fc in fe.FAMILIES.items():
                    if fam == "IT":
                        continue
                    keep = [c for c in cols if c not in fc or c == "group"]
                    ma = fit(tr, va, keep, y, cats)
                    sa = metrics(yt, pred(ma, te, keep, cats), q)
                    abl[f"without_{fam}"] = {"avg_precision": sa["avg_precision"], "auc": sa["auc"],
                                             "loss_ap": round(r["model"]["avg_precision"] - sa["avg_precision"], 4)}
                r["ablation"] = abl
                m.save_model(MOD / f"v2_{y[2:]}_transfer.json")
                clock_cols = ["group"] + fe.FAMILIES["A"] + fe.FAMILIES["R"]
                mc = fit(tr, va, clock_cols, y, cats)
                r["clock_rules_only"] = metrics(yt, pred(mc, te, clock_cols, cats), q)
                mc.save_model(MOD / f"v2_{y[2:]}_clockrules.json")
            else:
                m.save_model(MOD / f"v2_{y[2:]}_full.json")
            g = m.get_score(importance_type="gain")
            imp_all += [{"label": y, "model": name, "feature": k, "gain": v} for k, v in g.items()]
            met[f"{y}_{name}"] = r
            log(y, name, json.dumps(r["model"]), "| freq", r["baseline_frequency"]["auc"], "| rules", r["baseline_rules"]["auc"])

    # test-set projects for the demo page (works CUPs, health facilities): features, labels, ids
    keep = fe.TRANSFER + ["CUP", "owner", "cutoff", "y_will", "y_might", "will_m", "next_m", "will_date", "IT_category"]
    demo = rows[(rows.split == "test") & works & rows.P_facility.isin(["hospital", "territorial", "rsa", "other_health"])][keep]
    demo.to_parquet(DATA / "v2_test_rows.parquet", index=False)
    log("demo test rows", len(demo), demo.CUP.nunique(), "projects")

    # timing: months from cutoff to the first event, conditional on an event within H (transfer features, works)
    aprm = dict(objective="survival:aft", eval_metric="aft-nloglik", aft_loss_distribution="normal",
                aft_loss_distribution_scale=1.0, max_depth=5, eta=0.05, subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", nthread=3, seed=SEED)
    for y, lag in (("y_will", "will_m"), ("y_might", "next_m")):
        ev = rows[(rows[y] == 1) & works]
        def dm(d):
            x = xgb.DMatrix(to_x(d, fe.TRANSFER, cats), enable_categorical=True)
            v = d[lag].clip(lower=0.25).to_numpy()
            x.set_float_info("label_lower_bound", v); x.set_float_info("label_upper_bound", v)
            return x
        tr, va, te = (ev[ev.split == s] for s in ("train", "val", "test"))
        a = xgb.train(aprm, dm(tr), 2000, evals=[(dm(va), "val")], early_stopping_rounds=100, verbose_eval=False)
        p = a.predict(dm(te), iteration_range=(0, a.best_iteration + 1))
        t = te[lag].clip(lower=0.25).to_numpy()
        met[f"timing_{y}"] = {"train_events": len(tr), "test_events": len(te),
                              "median_abs_err_months": round(float(np.median(np.abs(p - t))), 2),
                              "baseline_median_abs_err_months": round(float(np.median(np.abs(np.median(tr[lag]) - t))), 2),
                              "spearman": round(float(pd.Series(p).corr(pd.Series(t), method="spearman")), 3),
                              "test_lag_quartiles": pd.Series(t).quantile([.25, .5, .75]).round(1).to_dict()}
        a.save_model(MOD / f"v2_timing_{y[2:]}.json")
        log("timing", y, met[f"timing_{y}"])

    (MOD / "v2_meta.json").write_text(json.dumps({"cats": cats, "transfer": fe.TRANSFER,
                                                  "clockrules": ["group"] + fe.FAMILIES["A"] + fe.FAMILIES["R"], "full": full, "horizon": H,
                                                  "groups": fe.GROUPS}, ensure_ascii=False))
    (RES / "v2_metrics.json").write_text(json.dumps(met, indent=1, ensure_ascii=False, default=str))
    pd.DataFrame(imp_all).sort_values(["label", "model", "gain"], ascending=[True, True, False]).to_csv(RES / "v2_importance.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
