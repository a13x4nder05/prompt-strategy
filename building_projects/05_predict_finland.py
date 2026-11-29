"""Building projects, step 5: apply the Italy-trained models to Finnish hospital projects, compare with Hilma.

The Finnish project is mapped to Italy's OpenCUP features (new construction of a hospital, regional funding,
health-authority owner, cost, start year, keyword flags from its scope). Region is unseen ("NA").
Backtest: the buyer's actual Hilma medtech notices (CPV 331*/33000000) after construction start, by CPV group.
Caveat: Hilma's avp index stops at 2023-08-31, and the buyer's medtech notices include routine buying that is
not caused by the new building.

Outputs: results/fi_predictions.json
Usage: python 05_predict_finland.py
"""
import json, pathlib
import numpy as np, pandas as pd, xgboost as xgb

HERE = pathlib.Path(__file__).resolve().parent
RES, MOD = HERE / "results", HERE / "models"
GROUP_NAMES = {"3300": "Medical equipment (generic)", "3310": "Imaging / radiotherapy / dental", "3311": "Imaging (X-ray, CT, MRI, US)",
               "3312": "Examination & monitoring", "3313": "Dental instruments", "3314": "Medical consumables",
               "3315": "Radiotherapy / therapy devices", "3316": "Operating theatre", "3317": "Anaesthesia & resuscitation",
               "3318": "Functional support (dialysis, ...)", "3319": "Misc. devices & hospital furniture"}
PROJECTS = {
    "Assi (Kanta-Häme, Hämeenlinna)": dict(start="2019-05-05", cost=550e6, org="Kanta-Häme",
        text="nuovo ospedale nuova realizzazione terapia intensiva pronto soccorso blocco operatorio radiologia laboratori ostetricia pediatria"),
    "Uusi Tays (Pirkanmaa, Tampere)": dict(start="2018-10-09", cost=600e6, org="Pirkanma",
        text="nuovo ospedale ampliamento terapia intensiva pronto soccorso blocco operatorio radiologia laboratori oncologia ostetricia"),
}


def row(p, KW):
    r = {"kind": "health_building", "CODICE_NATURA_INTERVENTO": "03", "CODICE_TIPO_INTERVENTO": "01",
         "CODICE_CATEGORIA_INTERVENTO": "111", "REGIONE": "NA", "COPERTURA_FINANZIARIA": "REGIONALE",
         "log_cost": float(np.log1p(p["cost"])), "year": int(min(max(pd.Timestamp(p["start"]).year, 2018), 2026))}
    import re
    for k, rx in KW.items():
        r[k] = int(bool(re.search(rx, p["text"])))
    r.update(owner_health_auth=1, owner_region=0, pnrr=0, has_master=0)
    return r


def main():
    meta = json.loads((MOD / "features.json").read_text())
    clf, aft = xgb.Booster(), xgb.Booster()
    clf.load_model(MOD / "clf.json")
    # timing from the building-works model (nature 03) when present: hospital builds, not equipment CUPs
    aft.load_model(MOD / ("aft_building.json" if (MOD / "aft_building.json").exists() else "aft.json"))
    notices = pd.read_csv(RES / "fi_chain_notices.csv", parse_dates=["date"])
    notices["groups"] = notices.cpv.fillna("").str.findall(r"\d{8}").apply(lambda c: sorted({x[:4] for x in c if x.startswith("33")}))
    out = {}
    for name, p in PROJECTS.items():
        base = row(p, meta["keywords"])
        X = pd.DataFrame([dict(base, group=g) for g in meta["groups"]])[meta["feat_cols"]]
        for c, cats in meta["cats"].items():
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        dm = xgb.DMatrix(X, enable_categorical=True)
        prob, months = clf.predict(dm), aft.predict(dm)
        start = pd.Timestamp(p["start"])
        med = notices[(notices.stage == "medtech") & notices.org.str.contains(p["org"]) & (notices.date >= start)]
        actual = med.explode("groups").dropna(subset=["groups"])
        act = actual.groupby("groups").agg(n=("id", "size"), first=("date", "min"))
        rows = []
        for g, pr, mo in zip(meta["groups"], prob, months):
            a = act.loc[g] if g in act.index else None
            rows.append({"group": g, "name": GROUP_NAMES.get(g, g), "p_tender_48m": round(float(pr), 3),
                         "pred_months_to_first": round(float(mo), 1),
                         "pred_date": str((start + pd.DateOffset(days=int(mo * 30.44))).date()),
                         "actual_notices": int(a.n) if a is not None else 0,
                         "actual_first": str(a["first"].date()) if a is not None else None,
                         "actual_months_to_first": round((a["first"] - start).days / 30.44, 1) if a is not None else None})
        rows.sort(key=lambda r: -r["p_tender_48m"])
        out[name] = {"start": p["start"], "cost_eur": p["cost"], "groups": rows,
                     "actual_medtech_notices_after_start": int(len(med)),
                     "sample_titles": med.sort_values("date").title.str[:80].head(12).tolist()}
    (RES / "fi_predictions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for n, o in out.items():
        print(n, o["actual_medtech_notices_after_start"])
        for r in o["groups"]:
            print("  ", r)


if __name__ == "__main__":
    main()
