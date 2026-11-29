"""Build the demo page's data: per project x CPV group, the prediction as of the cutoff, why, and what happened.

Projects: all Finnish health building projects (08_finland_rows.py) and a sample of Italian test-split projects
(07_train_v2.py: works CUPs in the last 15% of time, never seen in training or early stopping).
Per project x group:
  p_will / p_might   transfer models (v2_will_transfer, v2_might_transfer), as of the cutoff
  months             timing model (v2_timing_might), months after the cutoff
  contrib            SHAP contributions (log-odds) of every feature, from XGBoost pred_contribs, plus family sums
  path               the decision path through the tree with the largest leaf value for this row (real splits)
  rules              which units in the project require this group, and the legal source
  actual             what happened in the 36 months after the cutoff, with links to the source notices
Also verification metrics on Finland (observable projects) vs the frequency and group-rate baselines.

Output: results/demo_data.json
Usage: python 09_demo_data.py
"""
import json, pathlib, sys, zipfile
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fe  # noqa: E402

DATA, RES, MOD, RAW = HERE / "data", HERE / "results", HERE / "models", HERE / "data_raw"
H = 36
N_ITALY = 240
FAM_NAME = {"P": "Project", "U": "Units in text", "R": "Rules & law", "A": "Buyer clock", "group": "CPV group"}
LABEL = {"group": "CPV group", "P_facility": "facility type", "P_work": "work type", "P_log_cost": "log cost",
         "P_year": "year", "P_text_len": "description length", "R_n_units": "units requiring this group",
         "R_required": "required by units in text", "R_law_required": "required by law", "R_any_required": "required (text or law)",
         "A_calls_1y": "buyer tenders in group, 12 m", "A_calls_3y": "buyer tenders in group, 36 m",
         "A_months_since_call": "months since buyer's last tender in group", "A_median_gap": "buyer's usual gap (months)",
         "A_dueness": "dueness (since last / usual gap)", "A_buyer_calls_1y": "buyer medtech tenders, 12 m",
         "A_buyer_calls_3y": "buyer medtech tenders, 36 m", "A_share_group_3y": "group share of buyer's tenders",
         "A_quiet": "quiet pair (no tender in 12 m)"}
LABEL.update({f"U_{u}": f"unit: {u.replace('_', ' ')}" for u in fe.UNITS})


def family(c):
    return "group" if c == "group" else c.split("_")[0]


def to_x(df, cols, cats):
    X = df[cols].copy()
    for c in cols:
        if c in cats:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


class Explainer:
    """Decision path of a row through the tree with the largest |leaf value| (plain dicts: fast)."""
    def __init__(self, booster, cols, cats, ntree=None):
        self.b, self.cols, self.cats, self.ntree = booster, cols, cats, ntree
        t = booster.trees_to_dataframe()
        self.node = {r.ID: r for r in t.itertuples(index=False)}
        self.leaf = {r.ID: r.Gain for r in t.itertuples(index=False) if r.Feature == "Leaf"}
        self.checked = self.matched = 0

    def leaves(self, X):
        kw = {"iteration_range": (0, self.ntree)} if self.ntree else {}
        return self.b.predict(xgb.DMatrix(X, enable_categorical=True), pred_leaf=True, **kw).astype(int)

    def path(self, row, leaves):
        vals = np.array([self.leaf[f"{i}-{l}"] for i, l in enumerate(leaves)])
        k = int(np.argmax(np.abs(vals)))
        node, steps = f"{k}-0", []
        while True:
            n = self.node[node]
            if n.Feature == "Leaf":
                break
            f = n.Feature
            v = row[f]
            if isinstance(n.Category, (list, np.ndarray)) and len(n.Category):
                names = [self.cats[f][int(c)] for c in n.Category if int(c) < len(self.cats[f])]
                # listed categories go to 'Yes' (checked against pred_leaf on 300 rows: 99.97% of paths match)
                go_yes = (str(v) in names) if pd.notna(v) else None
                cond = ["in", names[:6]]
            else:
                go_yes = (float(np.float32(v)) < n.Split) if pd.notna(v) else None
                cond = ["<", round(float(n.Split), 4)]
            nxt = n.Missing if go_yes is None else (n.Yes if go_yes else n.No)
            steps.append([f, cond[0], cond[1], None if pd.isna(v) else (str(v) if f in self.cats else round(float(v), 3)),
                          "missing" if go_yes is None else ("yes" if go_yes else "no")])
            node = nxt
        ok = node == f"{k}-{leaves[k]}"
        self.checked += 1; self.matched += int(ok)
        return {"tree": k, "of": len(leaves), "leaf": round(float(vals[k]), 3), "steps": steps, "ok": ok}


def score(df, model, cols, cats, ntree=None):
    X = to_x(df, cols, cats)
    d = xgb.DMatrix(X, enable_categorical=True)
    kw = {"iteration_range": (0, ntree)} if ntree else {}
    p = model.predict(d, **kw)
    c = model.predict(d, pred_contribs=True, **kw)
    return X, p, c


def contrib_of(c, i, r, cols, cats):
    fam, top = {}, []
    for j, f in enumerate(cols):
        fam[family(f)] = fam.get(family(f), 0) + float(c[i, j])
        top.append((f, float(c[i, j])))
    top = sorted(top, key=lambda t: -abs(t[1]))[:8]
    return {"bias": round(float(c[i, -1]), 3), "fam": {k: round(v, 3) for k, v in fam.items()},
            "top": [[f, None if pd.isna(r[f]) else (str(r[f]) if f in cats else round(float(r[f]), 3)), round(v, 3)] for f, v in top]}


def quantile_eval(q10, q50, q90, lo80, hi80, lo90, hi90, true, base):
    """Timing accuracy of the EU quantile model (point = q50, calibrated 80/90% bands); PIT from a lognormal
    fitted through q10/q50/q90."""
    from scipy.stats import norm
    true = np.asarray(true, float)
    mu = np.log(np.maximum(q50, .3)); sg = np.maximum((np.log(np.maximum(q90, .5)) - np.log(np.maximum(q10, .3))) / (2 * 1.2816), .2)
    pit = norm.cdf((np.log(np.maximum(true, .05)) - mu) / sg)
    err, berr = np.abs(q50 - true), np.abs(base - true)
    return {"n": int(len(true)), "coverage80": round(float(((true >= lo80) & (true <= hi80)).mean()), 3),
            "coverage90": round(float(((true >= lo90) & (true <= hi90)).mean()), 3),
            "width80_median_months": round(float(np.median(hi80 - np.maximum(lo80, 0))), 1),
            "median_abs_err_months": round(float(np.median(err)), 2), "within3": round(float((err <= 3).mean()), 3),
            "within6": round(float((err <= 6).mean()), 3),
            "baseline": {"constant_months": round(float(base), 1), "median_abs_err_months": round(float(np.median(berr)), 2),
                         "within3": round(float((berr <= 3).mean()), 3), "within6": round(float((berr <= 6).mean()), 3)},
            "pit_hist": np.histogram(pit, bins=10, range=(0, 1))[0].tolist()}


SIGMA = 1.0   # set in main(): fitted on the earlier half of the Italian test events (training used scale 1.0)


def tdist(med, q=None, t=None):
    """Lognormal(log med, SIGMA) truncated to (0, H]: quantile q or cdf at t."""
    from scipy.stats import norm
    mu = np.log(np.maximum(med, 0.05))
    fh = norm.cdf((np.log(H) - mu) / SIGMA)
    if q is not None:
        return np.exp(mu + SIGMA * norm.ppf(np.clip(q * fh, 1e-9, 1 - 1e-9)))
    return norm.cdf((np.log(np.maximum(t, 0.05)) - mu) / SIGMA) / fh


MARGIN = {50: 0.0, 80: 0.0}   # conformal widening in log-months, set in main() on the calibration half


def bands(pred):
    """Central 50% / 80% bands of the truncated curve, widened by the conformal margins, clipped to (0, H]."""
    l50, u50, l80, u80 = (tdist(pred, q=q) for q in (.25, .75, .1, .9))
    w = lambda lo, hi, m: (np.maximum(lo * np.exp(-m), 0), np.minimum(hi * np.exp(m), H))
    return (*w(l50, u50, MARGIN[50]), *w(l80, u80, MARGIN[80]))


def conformal(pred, true):
    t = np.log(np.maximum(np.asarray(true, float), .05))
    out = {}
    for lev, (a, b) in ((50, (.25, .75)), (80, (.1, .9))):
        lo, hi = np.log(tdist(pred, q=a)), np.log(tdist(pred, q=b))
        sc = np.maximum(lo - t, t - hi)
        out[lev] = float(max(0.0, np.quantile(sc, lev / 100)))
    return out


def timing_eval(pred, true, base):
    """Held-out timing accuracy: point = truncated median; bands = conformal-widened central 50% / 80%."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    point = tdist(pred, q=0.5)
    l50, u50, l80, u80 = bands(pred)
    pit = tdist(pred, t=true)
    err, berr = np.abs(point - true), np.abs(base - true)
    return {"n": int(len(true)), "coverage50": round(float(((true >= l50) & (true <= u50)).mean()), 3),
            "coverage80": round(float(((true >= l80) & (true <= u80)).mean()), 3),
            "width80_median_months": round(float(np.median(u80 - l80)), 1),
            "median_abs_err_months": round(float(np.median(err)), 2), "within3": round(float((err <= 3).mean()), 3),
            "within6": round(float((err <= 6).mean()), 3),
            "baseline": {"constant_months": round(float(base), 1), "median_abs_err_months": round(float(np.median(berr)), 2),
                         "within3": round(float((berr <= 3).mean()), 3), "within6": round(float((berr <= 6).mean()), 3)},
            "pit_hist": np.histogram(pit, bins=10, range=(0, 1))[0].tolist()}


def metrics(y, s):
    if y.sum() == 0 or y.sum() == len(y):
        return None
    k = max(1, int(len(s) * 0.05))
    return {"rows": int(len(y)), "base_rate": round(float(y.mean()), 3), "auc": round(roc_auc_score(y, s), 3),
            "avg_precision": round(average_precision_score(y, s), 3),
            "precision_top5pct": round(float(y[np.argsort(-s)[:k]].mean()), 3)}


def main():
    meta = json.loads((MOD / "v2_meta.json").read_text())
    cats, cols = meta["cats"], meta["transfer"]
    mw, mm, mt = xgb.Booster(), xgb.Booster(), xgb.Booster()
    mw.load_model(MOD / "v2_will_transfer.json"); mm.load_model(MOD / "v2_might_transfer.json")
    mt.load_model(MOD / "v2_timing_might.json")
    ex_w, ex_m = Explainer(mw, cols, cats), Explainer(mm, cols, cats)
    v2 = json.loads((RES / "v2_metrics.json").read_text())

    # ---------- Finland
    fr = pd.read_parquet(DATA / "fi_rows.parquet")
    fp = pd.read_parquet(DATA / "fi_projects.parquet").set_index("pid")
    ev = pd.read_parquet(DATA / "fi_med_events.parquet")
    # ---------- Italy (test split sample: all projects with a linked tender + random others)
    it = pd.read_parquet(DATA / "v2_test_rows.parquet")
    pos = it.groupby("CUP").y_will.max()
    rng = np.random.default_rng(0)
    pick = list(pos[pos == 1].index[:N_ITALY // 2])
    rest = pos[pos == 0].index.to_numpy()
    pick += list(rng.choice(rest, size=min(len(rest), N_ITALY - len(pick)), replace=False))
    it = it[it.CUP.isin(pick)].reset_index(drop=True)
    src = DATA / ("opencup_wide.parquet" if (DATA / "opencup_wide.parquet").exists() else "opencup_health.parquet")
    op = pd.read_parquet(src, columns=["CUP", "DESCRIZIONE_SINTETICA_CUP", "DESCRIZIONE_INTERVENTO", "SOGGETTO_TITOLARE",
                                       "REGIONE", "COMUNE", "COSTO_PROGETTO", "TIPOLOGIA_INTERVENTO", "CATEGORIA_INTERVENTO"])
    op = op[op.CUP.isin(pick)].drop_duplicates("CUP").set_index("CUP")
    med = pd.read_parquet(DATA / "it_med_contracts.parquet")
    with zipfile.ZipFile(RAW / "anac_cup_csv.zip") as zz:
        link = pd.read_csv(zz.open(zz.namelist()[0]), sep=";", dtype=str)
    link.columns = [c.strip().upper() for c in link.columns]
    link = link[link.CUP.isin(set(pick))].merge(med, on="CIG")

    out = {"generated": pd.Timestamp.now().isoformat(timespec="minutes"), "horizon_months": H,
           "groups": fe.GROUP_NAMES, "labels": LABEL, "families": FAM_NAME, "italy_metrics": v2, "projects": []}

    def build(rows, country):
        Xw, pw, cw = score(rows, mw, cols, cats)
        Xm, pm, cm = score(rows, mm, cols, cats)
        months = mt.predict(xgb.DMatrix(to_x(rows, cols, cats), enable_categorical=True))
        rows = rows.assign(p_will=pw, p_might=pm, months=months)
        lw, lm = ex_w.leaves(Xw), ex_m.leaves(Xm)
        res = []
        for i, r in rows.iterrows():
            def contrib(c):
                fam, top = {}, []
                for j, f in enumerate(cols):
                    fam[family(f)] = fam.get(family(f), 0) + float(c[i, j])
                    top.append((f, float(c[i, j])))
                top = sorted(top, key=lambda t: -abs(t[1]))[:8]
                return {"bias": round(float(c[i, -1]), 3), "fam": {k: round(v, 3) for k, v in fam.items()},
                        "top": [[f, None if pd.isna(r[f]) else (str(r[f]) if f in cats else round(float(r[f]), 3)), round(v, 3)] for f, v in top]}
            units = [u for u in fe.UNITS if r.get(f"U_{u}", 0) == 1]
            law_units = fe.LAWSETS[int(r.law_set)] if "law_set" in r and pd.notna(r.law_set) else []
            res.append({"group": r.group, "p_will": round(float(r.p_will), 3), "p_might": round(float(r.p_might), 3),
                        "months": round(float(r.months), 1),
                        "rules": fe.explain_rules(units, law_units, r.group),
                        "why_will": contrib(cw), "why_might": contrib(cm),
                        "path_will": ex_w.path(Xw.iloc[i], lw[i]), "path_might": ex_m.path(Xm.iloc[i], lm[i]),
                        "y_will": int(r.get("y_will", r.get("y_linked", 0))), "y_might": int(r.y_might),
                        "_row": i})
        return rows, res

    # Finland, Italy-only transfer model (kept as a comparison metric)
    fi_italy_projects = []
    rows, res = build(fr, "FI")
    byp = {}
    for x in res:
        byp.setdefault(rows.at[x.pop("_row"), "pid"], []).append(x)
    for pid, g in rows.groupby("pid", sort=False):
        f = fp.loc[pid]
        e = ev[(ev.owner == f.owner) & (ev.date >= f.cutoff) & (ev.date <= f.cutoff + pd.DateOffset(months=H))]
        items = byp[pid]
        for x in items:
            eg = e[e.group == x["group"]].sort_values("date")
            x["actual"] = [{"date": str(a.date.date()), "title": a.title[:120], "months": round((a.date - f.cutoff).days / 30.44, 1),
                            "url": f"https://www.hankintailmoitukset.fi/fi/public/procedure/{int(a.procurementProjectId)}/enotice/{int(a.id)}/",
                            "value": None if pd.isna(a.estimatedValue) or a.estimatedValue <= 0 else float(a.estimatedValue)}
                           for a in eg.head(12).itertuples()]
        fi_italy_projects.append({
            "id": pid, "country": "FI", "name": f.title, "buyer": f.org, "cutoff": str(f.cutoff.date()),
            "observed_until": str(min(f.cutoff + pd.DateOffset(months=H), pd.Timestamp("2023-08-31")).date()),
            "fully_observed": bool(f.observable), "facility": f.P_facility, "work": f.P_work,
            "value": None if pd.isna(f.value) else float(f.value),
            "units": [u for u in fe.UNITS if f[f"U_{u}"] == 1],
            "law": {0: None, 2: "VNa 583/2017 s.4 (large 24/7 emergency unit region)", 3: "VNa 583/2017 s.5 (joint 24/7 emergency at central hospital)"}[int(f.law_set)],
            "sources": [{"label": "Construction notice (cutoff)", "url": f"https://www.hankintailmoitukset.fi/fi/public/procedure/{int(f.procurement_id)}/enotice/{int(f.notice_id)}/"}]
                       + [{"label": f"Design notice: {t[:60]}", "url": None} for t in list(f.design_titles)],
            "groups": sorted(items, key=lambda x: -x["p_might"])})
    obs = rows[rows.pid.map(lambda p: bool(fp.loc[p].observable))]
    fin = {}
    for y, p in (("y_might", "p_might"), ("y_linked", "p_will")):
        yy, ss = obs[y].to_numpy(), obs[p].to_numpy()
        fin[y] = {"model": metrics(yy, ss),
                  "baseline_frequency": metrics(yy, obs.A_calls_3y.fillna(0).to_numpy() - 0.001 * obs.A_months_since_call.fillna(999).to_numpy()),
                  "baseline_rules": metrics(yy, obs.R_any_required.to_numpy() + 0.01 * obs.R_n_units.to_numpy())}
    out["finland_metrics_italy_model"] = {"projects": int(obs.pid.nunique()), "rows": int(len(obs)), **fin}

    # Finland, EU model (sources/12_finland_wide.py via 10_fi_wide_capture.py): Hilma + TED, regions across the reform
    em = json.loads((MOD / "eu_model_meta.json").read_text())
    ecols, ecats, ent = em["cols"], em["cats"], em["might_best_iteration"] + 1
    me = xgb.Booster(); me.load_model(MOD / "eu_might.json")
    ex_e = Explainer(me, ecols, ecats, ent)
    fw = pd.read_parquet(DATA / "fi_wide_features.parquet")
    fwp = pd.read_parquet(DATA / "fi_wide_projects.parquet").set_index("pid")
    calls = pd.read_parquet(DATA / "fi_wide_calls.parquet")
    fwm = json.loads((RES / "fi_wide_metrics.json").read_text())
    Xe, pe, ce = score(fw, me, ecols, ecats, ent)
    Xw2, pw2, cw2 = score(fw, mw, cols, cats)
    le, lw2 = ex_e.leaves(Xe), ex_w.leaves(Xw2)
    data_end = calls.date.max()
    for pid, g in fw.groupby("pid", sort=False):
        pr = fwp.loc[pid]
        c0 = g.cutoff.iloc[0]
        e = calls[(calls.owner == g.owner.iloc[0]) & (calls.date >= c0) & (calls.date <= c0 + pd.DateOffset(months=H))]
        items = []
        for i, r in g.iterrows():
            eg = e[e.group == r.group].sort_values("date")
            units = [u for u in fe.UNITS if r.get(f"U_{u}", 0) == 1]
            law_units = fe.LAWSETS[int(r.law_set)] if pd.notna(r.law_set) else []
            items.append({"group": r.group, "p_might": round(float(pe[i]), 3), "p_will": round(float(pw2[i]), 3),
                          "months": round(float(r.t_q50), 1), "tq": [round(float(r.t_q10), 1), round(float(r.t_q50), 1), round(float(r.t_q90), 1)],
                          "b80": [round(float(r.t80_lo), 1), round(float(r.t80_hi), 1)], "b90": [round(float(r.t90_lo), 1), round(float(r.t90_hi), 1)],
                          "rules": fe.explain_rules(units, law_units, r.group),
                          "why_might": contrib_of(ce, i, r, ecols, ecats), "why_will": contrib_of(cw2, i, r, cols, cats),
                          "path_might": ex_e.path(Xe.iloc[i], le[i]), "path_will": ex_w.path(Xw2.iloc[i], lw2[i]),
                          "y_might": int(r.y), "y_will": 0,
                          "actual": [{"date": str(a.date.date()), "title": (str(a.title) if isinstance(a.title, str) and a.title.strip() and a.title != "nan" else f"{a.source.upper()} medtech notice")[:120],
                                      "source": a.source, "months": round((a.date - c0).days / 30.44, 1), "url": a.url} for a in eg.head(12).itertuples()]})
        title = pr.title if isinstance(pr.title, str) and pr.title.strip() else f"{pr.buyer} construction (TED)"
        urls = pr.urls if isinstance(pr.urls, (list, np.ndarray)) else eval(pr.urls) if isinstance(pr.urls, str) else []
        r0 = g.iloc[0]
        out["projects"].append({
            "id": f"FI-{pid}", "country": "FI", "model": "eu", "name": str(title)[:140], "buyer": pr.buyer, "region": pr.region,
            "cutoff": str(c0.date()), "observed_until": str(min(c0 + pd.DateOffset(months=H), data_end).date()),
            "fully_observed": bool(pr.scored), "facility": r0.P_facility, "work": r0.P_work, "value": None if pd.isna(r0.P_log_cost) else float(np.expm1(r0.P_log_cost)),
            "units": [u for u in fe.UNITS if r0.get(f"U_{u}", 0) == 1],
            "law": {0: None, 2: "VNa 583/2017 s.4 (large 24/7 emergency unit region)", 3: "VNa 583/2017 s.5 (joint 24/7 emergency at central hospital)"}.get(int(r0.law_set)),
            "sources": [{"label": f"Construction notice {k + 1} ({'Hilma' if 'hankinta' in u else 'TED'})", "url": u} for k, u in enumerate(list(urls)[:4])],
            "groups": sorted(items, key=lambda x: -x["p_might"])})
    sc = fwm["scored_to_2023_11"]
    out["finland_metrics"] = {"source": "EU model (TED, trained without Finland), Hilma + TED outcomes",
                              "projects": fwm["projects_scored"], "rows": sc["model"]["rows"],
                              "y_might": {"model": sc["model"], "baseline_frequency": sc["baseline_frequency"],
                                          "baseline_group_rate": sc["baseline_group_rate"]},
                              "calibration": sc["calibration"]}

    # Italy
    rows, res = build(it, "IT")
    byc = {}
    for x in res:
        byc.setdefault(rows.at[x.pop("_row"), "CUP"], []).append(x)
    for cup, g in rows.groupby("CUP", sort=False):
        o = op.loc[cup] if cup in op.index else None
        c0 = g.cutoff.iloc[0]
        lk = link[link.CUP == cup]
        tend = med[(med.owner == g.owner.iloc[0]) & (med.kind == "cn-standard") & (med.value >= 60_000) &
                   (med.date >= c0) & (med.date <= c0 + pd.DateOffset(months=H))]
        items = byc[cup]
        for x in items:
            a1 = lk[lk.group == x["group"]].sort_values("date")
            a2 = tend[tend.group == x["group"]].sort_values("date").drop_duplicates("proc")
            x["actual"] = [{"date": str(a.date.date()), "title": f"CIG {a.CIG} (linked to this CUP)", "linked": True,
                            "months": round((a.date - c0).days / 30.44, 1), "value": None if pd.isna(a.value) else float(a.value),
                            "url": f"https://dati.anticorruzione.it/superset/dashboard/dettaglio_cig/?cig={a.CIG}"} for a in a1.head(8).itertuples()] + \
                          [{"date": str(a.date.date()), "title": f"Owner tender CIG {a.CIG}", "linked": False,
                            "months": round((a.date - c0).days / 30.44, 1), "value": None if pd.isna(a.value) else float(a.value),
                            "url": f"https://dati.anticorruzione.it/superset/dashboard/dettaglio_cig/?cig={a.CIG}"} for a in a2.head(6).itertuples()]
        name = (o.DESCRIZIONE_SINTETICA_CUP if o is not None else cup) or cup
        out["projects"].append({
            "id": cup, "country": "IT", "name": str(name)[:140], "buyer": None if o is None else o.SOGGETTO_TITOLARE,
            "cutoff": str(c0.date()), "observed_until": str((c0 + pd.DateOffset(months=H)).date()), "fully_observed": True,
            "facility": g.P_facility.iloc[0], "work": g.P_work.iloc[0],
            "value": None if o is None or pd.isna(o.COSTO_PROGETTO) else float(o.COSTO_PROGETTO),
            "units": [u for u in fe.UNITS if g[f"U_{u}"].iloc[0] == 1], "law": None,
            "sources": [{"label": "OpenCUP project", "url": f"https://www.opencup.gov.it/portale/web/opencup/home/progetto/-/cup/{cup}"}],
            "groups": sorted(items, key=lambda x: -x["p_will"])})

    # ---------- timeline accuracy on held-out data (first buyer tender in the group, given one within H)
    itall = pd.read_parquet(DATA / "v2_test_rows.parquet")
    global SIGMA
    ie = itall[(itall.y_might == 1) & itall.next_m.notna()].sort_values("cutoff")
    ip = mt.predict(xgb.DMatrix(to_x(ie, cols, cats), enable_categorical=True))
    half = len(ie) // 2
    cal_p, cal_t = ip[:half], ie.next_m.to_numpy()[:half]
    from scipy.stats import norm
    def nll(sg):
        mu = np.log(np.maximum(cal_p, .05)); z = (np.log(np.maximum(cal_t, .05)) - mu) / sg
        return -np.sum(norm.logpdf(z) - np.log(sg) - np.log(norm.cdf((np.log(H) - mu) / sg)))
    grid = np.arange(0.4, 3.01, 0.05)
    SIGMA = float(grid[np.argmin([nll(g) for g in grid])])
    it_med = float(np.median(cal_t))
    global MARGIN
    MARGIN = conformal(cal_p, cal_t)
    ie, ip = ie.iloc[half:], ip[half:]
    fe_ = fr[(fr.y_might == 1) & fr.observable & fr.next_m.notna()]
    fpred = mt.predict(xgb.DMatrix(to_x(fe_, cols, cats), enable_categorical=True))
    out["timeline"] = {"sigma": SIGMA, "horizon": H, "conformal_margin_log": MARGIN,
                       "italy_test": dict(timing_eval(ip, ie.next_m, it_med), baseline_note="median lag of the calibration half", eval="later half of the Italian test events; sigma fitted on the earlier half"),
                       "finland_italy_model": dict(timing_eval(fpred, fe_.next_m, it_med), baseline_note="median lag of the Italian calibration half")}
    ev_ = fw[(fw.y == 1) & fw.scored & fw.next_m.notna()]
    out["timeline"]["finland"] = dict(quantile_eval(ev_.t_q10.to_numpy(), ev_.t_q50.to_numpy(), ev_.t_q90.to_numpy(), ev_.t80_lo.to_numpy(),
                                                    ev_.t80_hi.to_numpy(), ev_.t90_lo.to_numpy(), ev_.t90_hi.to_numpy(), ev_.next_m, it_med),
                                      baseline_note="median lag of the Italian calibration half", model="EU quantile model, conformal-calibrated bands")
    print("timeline", json.dumps(out["timeline"]))
    out["path_check"] = {"will": [ex_w.matched, ex_w.checked], "might": [ex_m.matched, ex_m.checked]}
    out["path_check"]["eu"] = [ex_e.matched, ex_e.checked]
    # Italian projects: store the widened bands per group (EU-model groups already carry theirs)
    for pr in out["projects"]:
        if pr.get("model") == "eu":
            continue
        for g in pr["groups"]:
            l50, u50, l80, u80 = (float(np.ravel(v)[0]) for v in bands(np.array([g["months"]])))
            g["b80"], g["b90"], g["bn"] = [round(l50, 1), round(u50, 1)], [round(l80, 1), round(u80, 1)], ["50%", "80%"]
            g["tq"] = None
    print("decision paths ending at xgboost's own leaf:", out["path_check"])
    (RES / "demo_data.json").write_text(json.dumps(out, ensure_ascii=False, default=str, separators=(",", ":")))
    print("projects", len(out["projects"]), "size MB", round((RES / "demo_data.json").stat().st_size / 1e6, 1))
    print(json.dumps(out["finland_metrics"], indent=1))


if __name__ == "__main__":
    main()
