"""Per-country check of the EU chain model (sources/11_eu_chain.py): how well does it hold in each country?

Rebuilds the same rows as 11 (same features, labels and time split), loads models/eu_might.json, and scores the
held-out rows (validation + test: projects after the training period; Finland: all observable rows, never
trained on). Per country: projects, buyer match to medtech buyers, base rate, AUC, average precision, precision
at p>=0.8, and the frequency baseline's AUC.
Output: results/eu_country_eval.csv
Usage: python sources/13_eu_country_eval.py
"""
import importlib.util, json, pathlib
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("eu", HERE / "11_eu_chain.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
fe, MOD, RES = eu.fe, eu.MOD, eu.RES


def main():
    meta = json.loads((MOD / f"eu_model_meta{eu.SUFFIX}.json").read_text())
    ev = eu.med_events(); p = eu.projects(); f = eu.features(p)
    proj_n = p.country.value_counts()
    rows = f.loc[f.index.repeat(len(fe.GROUPS))].reset_index(drop=True)
    rows["group"] = fe.GROUPS * len(f)
    rows = fe.clock(rows, ev[["owner", "group", "date"]])
    key = [rows.country, rows.group, rows.cutoff.dt.year]
    for c in fe.COUNT_COLS:
        rows[c + "_pct"] = rows.groupby(key)[c].rank(pct=True).astype("float32")
    rows = fe.add_rules(rows, "law_set")
    rows["y"] = (rows.next_m <= eu.H).astype("int8")
    rows["observable"] = rows.cutoff <= eu.END - pd.DateOffset(months=eu.H)
    known = set(ev.owner)
    matched = rows.drop_duplicates("pid").assign(k=lambda d: d.owner.isin(known)).groupby("country").k.mean()
    rows = rows[rows.owner.isin(known) & rows.observable].reset_index(drop=True)
    ob = rows[rows.country.ne("FIN")]
    cut = ob.drop_duplicates("pid").sort_values("cutoff").cutoff
    t70 = cut.iloc[int(len(cut) * .70)]
    held = rows[(rows.cutoff >= t70) | rows.country.eq("FIN")]
    m = xgb.Booster(); m.load_model(MOD / f"eu_might{eu.SUFFIX}.json")
    held = held.assign(p=m.predict(xgb.DMatrix(eu.to_x(held, meta["cols"], meta["cats"]), enable_categorical=True),
                                   iteration_range=(0, meta["might_best_iteration"] + 1)))
    out = []
    for c, d in held.groupby("country"):
        y, s = d.y.to_numpy(), d.p.to_numpy()
        freq = d.A_calls_3y.fillna(0).to_numpy() - 0.001 * d.A_months_since_call.fillna(999).to_numpy()
        r = {"country": c, "projects_ted": int(proj_n.get(c, 0)), "buyer_match": round(float(matched.get(c, 0)), 2),
             "held_projects": int(d.pid.nunique()), "rows": len(d), "base_rate": round(float(y.mean()), 3)}
        if 0 < y.sum() < len(y) and len(d) >= 44:
            r.update(auc=round(roc_auc_score(y, s), 3), avg_precision=round(average_precision_score(y, s), 3),
                     freq_auc=round(roc_auc_score(y, freq), 3))
            hi = s >= 0.8
            if hi.sum() >= 10:
                r.update(n_p80=int(hi.sum()), precision_p80=round(float(y[hi].mean()), 3))
        out.append(r)
    o = pd.DataFrame(out).sort_values("projects_ted", ascending=False)
    o.to_csv(RES / f"eu_country_eval{eu.SUFFIX}.csv", index=False)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
