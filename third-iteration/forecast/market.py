"""Market layer: monthly medtech call volume per CPV group, 1-6 months ahead, reconciled with the pair model.

Series (from the corrected TED medtech notices, third-iteration/data):
  calls[g, t]   distinct call notices listing group g in month t (market volume)
  buyers[g, t]  distinct buyers with at least one call in g in month t (= pair-months; the pair model's unit)
  plus the same two series for all medtech groups together.

Model (same specification as scripts/train_ted_demand_state_space.py): log((y + 0.5) / publication days) =
local level + fixed 12-month seasonal + eForms regime shift, lognormal forecast with an 80% interval.
Parameters are estimated once on data before the first backtest origin, then each origin only filters the
data available at that origin (Codex's backtest found fixed parameters as accurate as monthly refits).

Backtest: origins 2025-05..2026-10; targets 2025-11..2026-10 (Codex's CPV 33 test year) at horizons 1, 3, 6.
Baselines: same month last year and the mean daily rate of the last three months, both scaled by
publication days.

Reconciliation: for each test cutoff m of the pair model and group g, shift the pair model's P(call in m)
on the logit scale so its sum over the scored pairs equals the 1-month market forecast of buyers[g, m] times
the share of buyer-months that come from scored pairs (estimated before the test). Ranking within a group is
unchanged; calibration across groups and months is what changes.
"""
import argparse
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from statsmodels.tsa.statespace.structural import UnobservedComponents

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "third-iteration" / "data"
MODELS = ROOT / "third-iteration" / "models"
CALENDAR = ROOT / "data" / "generated" / "ted-cpv33-demand" / "publication-calendar.csv"
M0 = pd.Period("2016-11", "M")
DATA_END = pd.Timestamp("2026-11-27")
EFORMS = pd.Timestamp("2023-11-01")
TRAIN_START = pd.Timestamp("2017-12-01")
HORIZON = 6


def publication_days():
    d = pd.to_datetime(pd.read_csv(CALENDAR).publication_date)
    days = d.groupby(d.dt.to_period("M").dt.to_timestamp()).size().astype(float)
    # the last data month is partial: count only publication days up to the data end
    last = DATA_END.to_period("M").to_timestamp()
    days[last] = float(((d >= last) & (d <= DATA_END)).sum())
    return days


def days_for(months, days):
    out = []
    for m in months:
        out.append(days.get(m, float(np.busday_count(m.date(), (m + pd.offsets.MonthBegin()).date()))))
    return np.array(out, float)


def series():
    e = pd.read_parquet(DATA / "events.parquet")
    pairs = pd.read_parquet(DATA / "pairs.parquet", columns=["pid", "buyer", "cpv4"])
    c = e[e.kind == "call"].merge(pairs, on="pid")
    c["month"] = [(M0 + int(m)).to_timestamp() for m in c.m]
    calls = c.drop_duplicates(["nid", "cpv4"]).groupby(["cpv4", "month"]).size().unstack(0)
    buyers = c.drop_duplicates(["buyer", "cpv4", "month"]).groupby(["cpv4", "month"]).size().unstack(0)
    calls["total"] = c.drop_duplicates("nid").groupby("month").size()
    buyers["total"] = c.drop_duplicates(["buyer", "month"]).groupby("month").size()
    idx = pd.date_range(TRAIN_START, DATA_END.to_period("M").to_timestamp(), freq="MS")
    return calls.reindex(idx).fillna(0), buyers.reindex(idx).fillna(0)


def model(y, days):
    rate = np.log((y.to_numpy() + 0.5) / days_for(y.index, days))
    s = pd.Series(rate, index=pd.DatetimeIndex(y.index, freq="MS"))
    exog = pd.DataFrame({"eforms": (s.index >= EFORMS).astype(float)}, index=s.index)
    return UnobservedComponents(s, level="local level", seasonal=12, stochastic_seasonal=False, exog=exog,
                                use_exact_diffuse=True)


def fit_params(y, days):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = model(y, days).fit(disp=False, maxiter=500)
        if not r.mle_retvals.get("converged", True):
            r = model(y, days).fit(disp=False, method="powell", maxiter=500)
    return r.params.to_numpy()


def forecast(y, days, params, steps=HORIZON):
    """median, p10, p90 counts for the `steps` months after y's last month."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = model(y, days).filter(params)
    fut = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=steps, freq="MS")
    f = r.get_forecast(steps=steps, exog=pd.DataFrame({"eforms": np.ones(steps)}, index=fut))
    mu, sd = f.predicted_mean.to_numpy(), np.sqrt(f.var_pred_mean.to_numpy())
    d = days_for(fut, days)
    q = lambda z: np.maximum(d * np.exp(mu + z * sd) - 0.5, 0)
    return fut, q(0), q(norm.ppf(0.1)), q(norm.ppf(0.9))


def baselines(y, days, fut):
    hist_rate = y / days_for(y.index, days)
    last3 = hist_rate.iloc[-3:].mean()
    d = days_for(fut, days)
    lag12 = []
    for t, dd in zip(fut, d):
        t0 = t - pd.DateOffset(years=1)
        lag12.append(hist_rate.get(t0, last3) * dd)
    return np.array(lag12), last3 * d


def backtest(table, days, first_origin="2025-05", targets=("2025-11", "2026-10")):
    t0, t1 = pd.Timestamp(targets[0]), pd.Timestamp(targets[1])
    origins = pd.date_range(first_origin, t1, freq="MS")
    rows = []
    for col in table.columns:
        y_all = table[col]
        params = fit_params(y_all[y_all.index < origins[0]], days)
        for o in origins:
            hist = y_all[y_all.index < o]
            fut, med, lo, hi = forecast(hist, days, params)
            b12, b3 = baselines(hist, days, fut)
            for h, (t, a, b, c, d1, d2) in enumerate(zip(fut, med, lo, hi, b12, b3), start=1):
                if t0 <= t <= t1 and h in (1, 3, 6):
                    rows.append({"series": col, "origin": o, "target": t, "h": h, "actual": y_all[t],
                                 "state_space": a, "p10": b, "p90": c, "same_month_last_year": d1, "last_3_months": d2})
    return pd.DataFrame(rows), {c: fit_params(table[c], days).tolist() for c in table.columns}


WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SCALES = np.round(np.arange(1.0, 3.01, 0.05), 2)   # widen only: never narrow the model's own interval


def choose_blend(val):
    """per (scope, horizon): weight on the state-space median vs the mean of the two baselines, and a
    log-scale widening of the 80% interval, both chosen on validation targets before the test year."""
    val = val.assign(scope=np.where(val.series == "total", "total", "groups"), base=(val.same_month_last_year + val.last_3_months) / 2)
    out = {}
    for (scope, h), g in val.groupby(["scope", "h"]):
        wape = {w: float((w * g.state_space + (1 - w) * g.base - g.actual).abs().sum() / g.actual.sum()) for w in WEIGHTS}
        w = min(wape, key=wape.get)
        med = w * g.state_space + (1 - w) * g.base
        cov = {k: float(((g.actual >= med * (g.p10 / g.state_space.clip(lower=1e-9)) ** k)
                         & (g.actual <= med * (g.p90 / g.state_space.clip(lower=1e-9)) ** k)).mean()) for k in SCALES}
        k = min(cov, key=lambda x: (abs(cov[x] - 0.8), x))
        out[f"{scope}_h{h}"] = {"weight_state_space": w, "interval_scale": float(k), "validation_wape": wape[w],
                                "validation_coverage": cov[k]}
    return out


def apply_blend(bt, blend):
    bt = bt.assign(scope=np.where(bt.series == "total", "total", "groups"))
    w = np.array([blend[f"{s}_h{h}"]["weight_state_space"] for s, h in zip(bt.scope, bt.h)])
    k = np.array([blend[f"{s}_h{h}"]["interval_scale"] for s, h in zip(bt.scope, bt.h)])
    base = (bt.same_month_last_year + bt.last_3_months) / 2
    ss = bt.state_space.clip(lower=1e-9)
    bt["blend"] = w * bt.state_space + (1 - w) * base
    bt["blend_p10"] = bt.blend * (bt.p10 / ss) ** k
    bt["blend_p90"] = bt.blend * (bt.p90 / ss) ** k
    return bt.drop(columns="scope")


def summarize(bt):
    out = {}
    for (scope, h), g in bt.assign(scope=np.where(bt.series == "total", "total", "groups")).groupby(["scope", "h"]):
        r = {"rows": len(g), "actual_mean": float(g.actual.mean())}
        for mname in ("state_space", "blend", "same_month_last_year", "last_3_months"):
            err = (g[mname] - g.actual).abs()
            r[mname] = {"mae": float(err.mean()), "wape": float(err.sum() / g.actual.sum())}
        r["interval_80_coverage"] = float(((g.actual >= g.p10) & (g.actual <= g.p90)).mean())
        r["blend_interval_80_coverage"] = float(((g.actual >= g.blend_p10) & (g.actual <= g.blend_p90)).mean())
        out[f"{scope}_h{h}"] = r
    return out


def share_known(buyers):
    """share of buyer-group-months (per group) coming from pairs scored by the pair model, before the test."""
    out = {}
    num, den = {}, {}
    pairs = pd.read_parquet(DATA / "pairs.parquet", columns=["pid", "cpv4"])
    for mo in pd.period_range("2024-11", "2025-10", freq="M"):
        x = pd.read_parquet(DATA / "panel" / f"m={mo}.parquet", columns=["pid", "first_k"]).merge(pairs, on="pid")
        k = x[x.first_k == 0].groupby("cpv4").size()
        t = mo.to_timestamp()
        for g, v in k.items():
            num[g] = num.get(g, 0) + v
            den[g] = den.get(g, 0) + buyers.at[t, g]
    for g in num:
        out[g] = num[g] / den[g] if den[g] else 1.0
    return out


def reconcile(pred_name, buyers, days, params):
    pred = pd.read_parquet(MODELS / pred_name / "test_predictions.parquet")
    pairs = pd.read_parquet(DATA / "pairs.parquet", columns=["pid", "cpv4"])
    pred = pred[pred.follow >= 1].merge(pairs, on="pid")
    pred["y"] = (pred.first_k == 0).astype(int)
    share = share_known(buyers)
    adj = np.empty(len(pred))
    targets = []
    for (m, g), idx in pred.groupby(["m", "cpv4"]).groups.items():
        t = (M0 + int(m)).to_timestamp()
        hist = buyers[g][buyers.index < t]
        _, med, _, _ = forecast(hist, days, np.array(params[g]), steps=1)
        target = float(med[0]) * share.get(g, 1.0)
        p = np.clip(pred.loc[idx, "p0"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        if target <= 0 or target >= len(p):
            adj[pred.index.get_indexer(idx)] = p
            continue
        z = logit(p)
        delta = brentq(lambda dd: expit(z + dd).sum() - target, -10, 10)
        adj[pred.index.get_indexer(idx)] = expit(z + delta)
        targets.append({"m": int(m), "cpv4": g, "pair_model_sum": float(p.sum()), "market_target": target,
                        "actual": int(pred.loc[idx, "y"].sum())})
    pred["p0_reconciled"] = adj
    tg = pd.DataFrame(targets)

    def calib(col):
        s = pred.groupby(["m", "cpv4"]).agg(p=(col, "sum"), y=("y", "sum"))
        return float((s.p - s.y).abs().sum() / s.y.sum())
    res = {}
    for col in ("p0", "p0_reconciled"):
        p = np.clip(pred[col].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        res[col] = {"brier": float(brier_score_loss(pred.y, p)), "log_loss": float(log_loss(pred.y, p)),
                    "auc": float(roc_auc_score(pred.y, p)), "ap": float(average_precision_score(pred.y, p)),
                    "group_month_count_wape": calib(col)}
    res["rows"] = len(pred)
    res["share_of_buyer_months_from_scored_pairs"] = share
    return res, pred, tg


def live(calls, buyers, days, params_c, params_b, blend):
    """6-month forecast from the data end. Nov 2026 is partial, so the forecast origin is Dec 2026 and the
    baselines use daily rates (partial-month counts are divided by its observed publication days)."""
    rows = []
    for name, table, params in (("calls", calls, params_c), ("buyers_calling", buyers, params_b)):
        for col in table.columns:
            fut, med, lo, hi = forecast(table[col], days, np.array(params[col]))
            b12, b3 = baselines(table[col], days, fut)
            scope = "total" if col == "total" else "groups"
            for h, (t, a, b, c, x12, x3) in enumerate(zip(fut, med, lo, hi, b12, b3), start=1):
                key = f"{scope}_h{min((1, 3, 6), key=lambda v: abs(v - h))}"
                w, k = blend[name][key]["weight_state_space"], blend[name][key]["interval_scale"]
                m = w * a + (1 - w) * (x12 + x3) / 2
                rows.append({"series": name, "cpv4": col, "month": t.strftime("%Y-%m"), "horizon": h,
                             "median": round(float(m), 1), "p10": round(float(m * (b / max(a, 1e-9)) ** k), 1),
                             "p90": round(float(m * (c / max(a, 1e-9)) ** k), 1),
                             "state_space_median": round(float(a), 1)})
    return pd.DataFrame(rows)


def main(pred_name):
    out = MODELS / "market"
    out.mkdir(parents=True, exist_ok=True)
    days = publication_days()
    calls, buyers = series()
    # Nov 2026 is partial (data end 27th); it is used only for the live forecast, never as a backtest actual
    bt_c, params_c = backtest(calls.iloc[:-1], days)
    bt_b, params_b = backtest(buyers.iloc[:-1], days)
    # validation year (targets 2024-11..2025-10, parameters fitted before 2024-05) picks blend weights
    val_c, _ = backtest(calls.iloc[:-1], days, first_origin="2024-05", targets=("2024-11", "2025-10"))
    val_b, _ = backtest(buyers.iloc[:-1], days, first_origin="2024-05", targets=("2024-11", "2025-10"))
    blend = {"calls": choose_blend(val_c), "buyers_calling": choose_blend(val_b)}
    bt_c, bt_b = apply_blend(bt_c, blend["calls"]), apply_blend(bt_b, blend["buyers_calling"])
    res = {"blend_chosen_on_validation": blend, "calls": summarize(bt_c), "buyers_calling": summarize(bt_b)}
    res["calls_by_group_h1_wape"] = {
        g: {m: float((d[m] - d.actual).abs().sum() / d.actual.sum()) for m in ("state_space", "same_month_last_year",
                                                                              "last_3_months")}
        for g, d in bt_c[bt_c.h == 1].groupby("series")}
    # reconciliation uses parameters fitted before the pair model's first test cutoff (2025-12)
    pre = {c: fit_params(buyers[c][buyers.index < pd.Timestamp("2025-12-01")], days).tolist() for c in buyers.columns}
    rec, pred, tg = reconcile(pred_name, buyers, days, pre)
    res["reconciliation"] = rec
    json.dump(res, open(out / "backtest.json", "w"), indent=1, default=str)
    pd.concat([bt_c.assign(unit="calls"), bt_b.assign(unit="buyers_calling")]).to_csv(out / "backtest-rows.csv", index=False)
    tg.to_csv(out / "reconciliation-targets.csv", index=False)
    lv = live(calls, buyers, days, params_c, params_b, blend)
    lv.to_csv(out / "forecast-live.csv", index=False)
    return res, lv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="late-rescored", help="pair-model predictions to reconcile")
    res, lv = main(ap.parse_args().pred)
    for unit in ("calls", "buyers_calling"):
        for k, v in res[unit].items():
            print(f"{unit:15s} {k:10s} " + " | ".join(f"{m} {v[m]['wape']:.3f}"
                                                   for m in ("state_space", "blend", "same_month_last_year", "last_3_months"))
                  + f" | 80% cov raw {v['interval_80_coverage']:.2f} blend {v['blend_interval_80_coverage']:.2f}")
    for k, v in res["reconciliation"].items():
        if isinstance(v, dict) and "brier" in v:
            print("reconcile", k, {a: round(b, 5) for a, b in v.items()})
    print(lv[(lv.series == "calls") & (lv.cpv4 == "total")].to_string(index=False))
