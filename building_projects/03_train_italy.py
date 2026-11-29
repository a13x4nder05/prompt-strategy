"""Building projects, step 3 (Italy): train the tender predictors on project x CPV-group rows.

Rows: every health CUP (OpenCUP, generated 2018-01 or later, when the ANAC CIG register starts) x 12 medtech CPV
groups (3300, 3310..3319, 4 digits). Label: a medtech contract (CIG) that carries the project's CUP in that group.
  1. XGBoost classifier, pooled over groups: P(a separate tender in group g within 48 months of the CUP).
     Trained only on CUPs with 48 months of follow-up; time split (CUP year <= 2020 train, 2021-22 test).
  2. XGBoost survival:aft: months from CUP generation to the first tender in the group, censored at data end
     for rows without one (interval-censored [t, inf)).
Features: project kind, nature, type, category, region, funding, PNRR, log cost, year, owner type, keyword flags
from the description (new hospital, Casa/Ospedale di Comunita, ICU, OR, radiology, ...), CPV group.

Outputs: models/clf.json, models/aft.json, models/features.json, results/train_metrics.json
Usage: python 03_train_italy.py
"""
import json, pathlib, re, time
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
DATA, RES, MOD = HERE / "data", HERE / "results", HERE / "models"
MOD.mkdir(exist_ok=True)
GROUPS = ["3300"] + [f"331{i}" for i in range(10)]
HORIZON = 48
KW = {"kw_new_hospital": r"nuovo ospedale|nuovo presidio|nuova costruzione|nuova realizzazione|realizzazione del nuovo",
      "kw_casa_comunita": r"casa della comunit|casa di comunit|case della comunit",
      "kw_osp_comunita": r"ospedale di comunit|ospedali di comunit",
      "kw_cot": r"centrale operativa territoriale|\bcot\b",
      "kw_icu": r"terapia intensiva|terapie intensive|rianimazione|semintensiv|sub.?intensiv",
      "kw_er": r"pronto soccorso|\bdea\b|emergenza",
      "kw_or": r"sala operatori|sale operatori|blocco operatorio|comparto operatorio",
      "kw_radiology": r"radiolog|diagnostica per immagini|\btac\b|\btc\b|risonanza|\brmn\b|angiograf|mammograf",
      "kw_lab": r"laboratori",
      "kw_dialysis": r"dialisi",
      "kw_oncology": r"oncolog|radioterapi|acceleratore",
      "kw_birth": r"ostetric|punto nascita|neonat|pediatr",
      "kw_equipment": r"apparecchiatur|attrezzatur|tecnologi|elettromedical|arredi",
      "kw_maintenance": r"manutenzion|antincendio|adeguamento sismico|messa in sicurezza|efficientamento",
      "kw_rsa": r"\brsa\b|residenza sanitaria|casa di riposo"}
CAT = ["kind", "CODICE_NATURA_INTERVENTO", "CODICE_TIPO_INTERVENTO", "CODICE_CATEGORIA_INTERVENTO", "REGIONE",
       "COPERTURA_FINANZIARIA", "group"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def features(p):
    f = pd.DataFrame(index=p.index)
    for c in CAT[:-1]:
        f[c] = p[c].fillna("NA").astype(str)
    f["log_cost"] = np.log1p(pd.to_numeric(p.COSTO_PROGETTO, errors="coerce"))
    f["year"] = p.cup_date.dt.year
    txt = (p.DESCRIZIONE_INTERVENTO.fillna("") + " " + p.DESCRIZIONE_SINTETICA_CUP.fillna("") + " " +
           p.STRUTTURA_INFRASTRUTTURA.fillna("")).str.lower()
    for k, rx in KW.items():
        f[k] = txt.str.contains(rx, regex=True).astype("int8")
    own = p.SOGGETTO_TITOLARE.fillna("").str.upper()
    f["owner_health_auth"] = own.str.contains(r"SANITAR|OSPEDALIER|\bASL\b|\bAUSL\b|\bASP\b|\bASST\b|\bULSS\b|IRCCS|POLICLINIC").astype("int8")
    f["owner_region"] = own.str.contains(r"^REGIONE").astype("int8")
    f["pnrr"] = (p.STRUMENTO_PROGRAMMAZIONE.fillna("") + " " + p.FINANZIAMENTO_PROGETTO.fillna("").astype(str)
                 ).str.upper().str.contains("PNRR|PIANO NAZIONALE DI RIPRESA").astype("int8")
    f["has_master"] = p.CUP_MASTER.fillna("").astype(str).str.len().gt(0).astype("int8")
    return f


def to_matrix(f, cats=None):
    f = f.copy()
    for c in CAT:
        f[c] = pd.Categorical(f[c], categories=cats[c] if cats else sorted(f[c].unique()))
    return f


def main():
    p = pd.read_parquet(DATA / "opencup_health.parquet")
    p["cup_date"] = pd.to_datetime(p.DATA_GENERAZIONE_CUP, format="%d-%b-%Y", errors="coerce")
    p = p[p.cup_date >= "2018-01-01"].reset_index(drop=True)
    d = pd.read_csv(RES / "direct_cup_medtech_contracts.csv", dtype={"cpv4": str, "CUP": str}, parse_dates=["date"])
    d["group"] = d.cpv4.str[:4]
    data_end = d.date.max()
    log("projects since 2018", len(p), "data end", data_end.date())

    first = d.groupby(["CUP", "group"]).date.min().rename("first").reset_index()
    base = features(p)
    base["CUP"], base["cup_date"] = p.CUP, p.cup_date
    rows = base.loc[base.index.repeat(len(GROUPS))].reset_index(drop=True)
    rows["group"] = GROUPS * len(base)
    rows = rows.merge(first, on=["CUP", "group"], how="left")
    rows["lag_m"] = ((rows["first"] - rows.cup_date).dt.days / 30.44).clip(lower=0)
    rows["follow_m"] = (data_end - rows.cup_date).dt.days / 30.44
    log("rows", len(rows), "with event", rows["first"].notna().sum())

    feat_cols = [c for c in rows.columns if c not in ("CUP", "cup_date", "first", "lag_m", "follow_m")]
    cats = {c: sorted(rows[c].astype(str).unique()) for c in CAT}
    X = to_matrix(rows[feat_cols], cats)

    # 1. classifier
    obs = rows.follow_m >= HORIZON
    y = (rows.lag_m <= HORIZON).astype(int)
    tr, te = obs & (rows.cup_date.dt.year <= 2020), obs & (rows.cup_date.dt.year.between(2021, 2022))
    prm = dict(objective="binary:logistic", eval_metric="auc", max_depth=5, eta=0.05, subsample=0.8,
               colsample_bytree=0.8, min_child_weight=5, tree_method="hist", nthread=4)
    dtr = xgb.DMatrix(X[tr], y[tr], enable_categorical=True)
    dte = xgb.DMatrix(X[te], y[te], enable_categorical=True)
    clf = xgb.train(prm, dtr, 600, evals=[(dte, "test")], early_stopping_rounds=80, verbose_eval=100)
    pte = clf.predict(dte, iteration_range=(0, clf.best_iteration + 1))
    yte = y[te].to_numpy()
    met = {"classifier": {"train_rows": int(tr.sum()), "test_rows": int(te.sum()), "test_pos_rate": float(yte.mean()),
                          "auc": round(roc_auc_score(yte, pte), 4), "aucpr": round(average_precision_score(yte, pte), 4),
                          "best_iter": int(clf.best_iteration)}}
    g_te = rows.loc[te, "group"].to_numpy()
    met["classifier"]["auc_by_group"] = {g: round(roc_auc_score(yte[g_te == g], pte[g_te == g]), 3)
                                         for g in GROUPS if 0 < yte[g_te == g].sum() < (g_te == g).sum()}
    # precision in the top 1% of rows
    k = max(1, int(len(pte) * 0.01))
    met["classifier"]["precision_top1pct"] = round(float(yte[np.argsort(-pte)[:k]].mean()), 4)
    log(json.dumps(met["classifier"]))
    # refit on everything observable
    clf_all = xgb.train(prm, xgb.DMatrix(X[obs], y[obs], enable_categorical=True), clf.best_iteration + 1)
    clf_all.save_model(MOD / "clf.json")

    # 2. survival:aft on all rows (events: exact lag; others censored at follow-up)
    # timing model conditional on a tender in the group (the classifier says whether): event rows only
    ev = rows["first"].notna()
    lo = rows.lag_m.clip(lower=0.25).fillna(0).to_numpy()
    hi = lo.copy()
    yr = rows.cup_date.dt.year
    a_tr, a_te = (ev & (yr <= 2022)).to_numpy(), (ev & (yr >= 2023)).to_numpy()
    aprm = dict(objective="survival:aft", eval_metric="aft-nloglik", aft_loss_distribution="normal",
                aft_loss_distribution_scale=1.0, max_depth=6, eta=0.08, subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", nthread=4)

    def dm(m):
        d_ = xgb.DMatrix(X[m], enable_categorical=True)
        d_.set_float_info("label_lower_bound", lo[m]); d_.set_float_info("label_upper_bound", hi[m])
        return d_
    atr, ate = dm(a_tr), dm(a_te)
    aft = xgb.train(aprm, atr, 600, evals=[(ate, "test")], early_stopping_rounds=40, verbose_eval=100)
    pred = aft.predict(ate, iteration_range=(0, aft.best_iteration + 1))
    evt = ev.to_numpy()[a_te]
    true = lo[a_te][evt]
    met["aft"] = {"train_rows": int(a_tr.sum()), "test_rows": int(a_te.sum()), "test_events": int(evt.sum()),
                  "median_abs_err_months_events": round(float(np.median(np.abs(pred[evt] - true))), 2),
                  "spearman_pred_vs_true_events": round(float(pd.Series(pred[evt]).corr(pd.Series(true), method="spearman")), 3),
                  "baseline_median_abs_err_months": round(float(np.median(np.abs(np.median(lo[a_tr]) - true))), 2),
                  "best_iter": int(aft.best_iteration)}
    log(json.dumps(met["aft"]))
    aft_all = xgb.train(aprm, dm(ev.to_numpy()), aft.best_iteration + 1)
    aft_all.save_model(MOD / "aft.json")

    # 3. timing for building works only (nature 03 = public works): equipment CUPs dominate the events above and
    # their contract follows the CUP within weeks, which is not what a hospital build looks like
    bw = (ev & (rows.CODICE_NATURA_INTERVENTO.astype(str) == "03")).to_numpy()
    b_tr, b_te = bw & (yr <= 2021).to_numpy(), bw & (yr >= 2022).to_numpy()
    btr, bte = dm(b_tr), dm(b_te)
    aftb = xgb.train(aprm, btr, 600, evals=[(bte, "test")], early_stopping_rounds=40, verbose_eval=100)
    pb = aftb.predict(bte, iteration_range=(0, aftb.best_iteration + 1))
    tb = lo[b_te]
    met["aft_building_works"] = {"train_events": int(b_tr.sum()), "test_events": int(b_te.sum()),
                                 "median_abs_err_months": round(float(np.median(np.abs(pb - tb))), 2),
                                 "baseline_train_median_abs_err_months": round(float(np.median(np.abs(np.median(lo[b_tr]) - tb))), 2),
                                 "spearman": round(float(pd.Series(pb).corr(pd.Series(tb), method="spearman")), 3),
                                 "train_lag_quartiles": pd.Series(lo[b_tr]).quantile([.25, .5, .75]).round(1).to_dict()}
    log(json.dumps(met["aft_building_works"]))
    xgb.train(aprm, dm(bw), aftb.best_iteration + 1).save_model(MOD / "aft_building.json")

    imp = clf_all.get_score(importance_type="gain")
    met["clf_top_features_gain"] = dict(sorted(((k, round(v, 1)) for k, v in imp.items()), key=lambda t: -t[1])[:15])
    met["base_rate_by_group_48m"] = rows[obs].assign(y=y[obs]).groupby("group").y.mean().round(4).to_dict()
    (MOD / "features.json").write_text(json.dumps({"feat_cols": feat_cols, "cats": cats, "groups": GROUPS,
                                                   "keywords": KW, "horizon_months": HORIZON}, ensure_ascii=False))
    (RES / "train_metrics.json").write_text(json.dumps(met, indent=1, ensure_ascii=False))
    log("done")


if __name__ == "__main__":
    main()
