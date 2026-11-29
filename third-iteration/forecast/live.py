"""Live scoring with the trained call forecaster, for other pipelines to call.

score(cutoff) returns one row per buyer x medtech CPV-group pair active at the cutoff month:
  p_month_0..p_month_11   chance that the pair's next call falls in month cutoff+k
  p_call_1m/3m/6m/12m     chance of a call within 1/3/6/12 months; the 1-month value is calibrated so its sum per
                          CPV group equals the market model's forecast of buyers calling in that group
  most_likely_month, window_start, window_end   peak month and the central 80% of the timing distribution
                          (given a call within 12 months)
evidence_text(rows) explains selected rows with the dated TED notices behind the forecast (evidence.py).

The model is models/late/model.txt (trained on cutoffs to 2024-11, labels resolved by 2025-11). The panel for the
cutoff is rebuilt from final/first_iteration/data/ted_buyer_notices.parquet when it is missing (about a minute).
"""
import json
import pathlib
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import evidence as ev  # noqa: E402
import market as mk  # noqa: E402
import panel as pn  # noqa: E402

TI = HERE.parent
MODEL = TI / "models" / "late"
FAMILY_TEXT = {"call_cycle": "buying cycle", "award_cycle": "award anniversary", "contract_end": "contract ending",
               "pin": "PIN or consultation", "buyer": "buyer active in other groups", "market": "season and market",
               "other": "other history"}


def ensure_panel(cutoff):
    m = (pd.Period(cutoff, "M") - pn.M0).n
    f = pn.OUT / pn.PANEL / f"m={cutoff}.parquet"
    if not f.exists() or not (pn.OUT / "pairs.parquet").exists():
        print(f"third-iteration panel for {cutoff} missing: building it", flush=True)
        pn.build([m])
    return f


def calibrate(p0, groups):
    """Shift P(call next month) per group on the logit scale to match the market forecast."""
    days = mk.publication_days()
    _, buyers = mk.series()
    share = mk.share_known(buyers)
    out = p0.copy()
    for g in np.unique(groups):
        loc = np.flatnonzero(groups == g)
        if g not in buyers:
            continue
        _, med, _, _ = mk.forecast(buyers[g], days, mk.fit_params(buyers[g], days), steps=1)
        target = float(med[0]) * share.get(g, 1.0)
        z = logit(np.clip(p0[loc], 1e-6, 1 - 1e-6))
        if 0 < target < len(loc):
            d = brentq(lambda v: expit(z + v).sum() - target, -10, 10)
            out[loc] = expit(z + d)
    return out


def score(cutoff="2026-12", calibrated=True):
    f = ensure_panel(cutoff)
    booster = lgb.Booster(model_file=str(MODEL / "model.txt"))
    cols = booster.feature_name()
    trained = json.load(open(MODEL / "train_countries.json"))
    pairs = pd.read_parquet(pn.OUT / "pairs.parquet")
    now = sorted(pairs.country.unique())
    remap = np.array([trained.index(c) if c in trained else -1 for c in now], dtype=np.float32)
    x = pd.read_parquet(f)
    x["country_id"] = remap[x.country_id.astype(int).to_numpy()]
    x = x.merge(pairs[["pid", "buyer", "cpv4", "country"]], on="pid", how="left").reset_index(drop=True)
    p = booster.predict(x[cols], num_threads=16)
    cum = np.cumsum(p[:, :12], 1)
    p1 = calibrate(p[:, 0], x.cpv4.to_numpy()) if calibrated else p[:, 0]
    adj = cum - p[:, :1] + p1[:, None]
    q = p[:, :12] / np.clip(p[:, :12].sum(1, keepdims=True), 1e-12, None)
    qc = np.cumsum(q, 1)
    months = [str(pd.Period(cutoff, "M") + k) for k in range(12)]
    out = pd.DataFrame({"pair": x.buyer + "#" + x.cpv4, "pid": x.pid, "buyer": x.buyer, "cpv4": x.cpv4,
                        "p_call_1m": p1, "p_call_3m": adj[:, 2], "p_call_6m": adj[:, 5], "p_call_12m": adj[:, 11],
                        "most_likely_month": [months[k] for k in p[:, :12].argmax(1)],
                        "window_start": [months[k] for k in (qc >= 0.1).argmax(1)],
                        "window_end": [months[k] for k in (qc >= 0.9).argmax(1)]})
    for k in range(12):
        out[f"p_month_{k}"] = p[:, k].astype(np.float32)
    out.attrs["panel"] = x
    return out


def evidence_text(scored, mask, horizon=12):
    """'why' text for the rows in `mask`: top evidence families and the dated TED notices behind them."""
    x = scored.attrs["panel"]
    booster = lgb.Booster(model_file=str(MODEL / "model.txt"))
    rows = x[mask.to_numpy() if hasattr(mask, "to_numpy") else mask].reset_index(drop=True)
    why = ev.explain(booster, booster.feature_name(), rows, horizon=horizon, notices=ev.Notices())
    texts = []
    for w in why:
        fams = ", ".join(FAMILY_TEXT.get(f, f) for f, _ in w["families"])
        cites = "; ".join(f"{e['kind']} {e['pubno']} ({e['published']})" + (f", contract ends {e['contract_end']}"
                                                                            if isinstance(e.get("contract_end"), str) else "")
                          for e in w["evidence"][:3])
        texts.append(f"third-iteration model: {fams or 'overall buying pattern'}" + (f" [{cites}]" if cites else ""))
    return pd.Series(texts, index=scored.index[mask.to_numpy() if hasattr(mask, "to_numpy") else mask])
