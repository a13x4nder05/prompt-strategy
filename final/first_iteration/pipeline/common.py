"""Shared settings: where results go, and the two evaluation schemes.

SPLIT_SCHEME (environment variable, set by run.py):
  asis       the splits each stage was built with (call model: train cutoffs 2019-01 .. 2024-01, test 2025;
             early check: train .. 2021-01, test 2022; link model: test TED awards from 2025-09-01). Results in
             results/.
  70_15_15   chronological train / validation / test, 70% / 15% / 15% of the rows in time order. Rows whose
             label window reaches the next block are purged (an embargo as long as the label horizon), so no
             training label is decided after the first validation or test cutoff. Validation picks the number
             of boosting rounds and calibration choices; the test block is scored once. Results in
             results/split_70_15_15/.

Every scheme keeps the feature lag of the stages: features use only what was published before each cutoff,
and national data (OpenTender) is lagged 24 months where it enters a model."""
import os, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
# the repository root (challenge sample in data/, the third-iteration forecaster, training-data/); the pipeline
# lives in final/first_iteration since 29 Nov 2026
REPO = next((p for p in ROOT.parents if (p / ".git").exists()), ROOT.parents[1])
DATA = ROOT / "data"
SCHEMES = ("asis", "70_15_15")
SCHEME = os.environ.get("SPLIT_SCHEME", "asis")
if SCHEME not in SCHEMES:
    raise ValueError(f"SPLIT_SCHEME must be one of {SCHEMES}, not {SCHEME!r}")
RESULTS = ROOT / "results" if SCHEME == "asis" else ROOT / "results" / "split_70_15_15"
RESULTS.mkdir(parents=True, exist_ok=True)
DATA_END = pd.Timestamp("2026-11-27")   # last publication date in the TED pull
FIRST_CUTOFF = pd.Timestamp("2019-01-01")
SHARES = (0.70, 0.15, 0.15)


def chrono_blocks(times, purge, shares=SHARES):
    """Masks (train, val, test) over rows with timestamps `times`, in time order.

    The purge gaps sit BETWEEN the blocks: a train row needs time + purge <= validation start, a validation row
    time + purge <= test start. The block edges (month starts) are chosen so the rows that are kept split as
    `shares` (70/15/15). Purged rows are left out of all three (their labels straddle two blocks)."""
    t = pd.Series(pd.to_datetime(np.asarray(times)))
    ts = np.sort(t.values)
    le = lambda x: np.searchsorted(ts, np.datetime64(x), side="right")   # rows with time <= x
    lt = lambda x: np.searchsorted(ts, np.datetime64(x), side="left")    # rows with time < x
    n = len(ts)
    cands = pd.date_range(pd.Timestamp(ts[0]).to_period("M").start_time, pd.Timestamp(ts[-1]), freq="MS")
    best = None
    for s0 in cands:
        n_te = n - lt(s0)
        if n_te == 0:
            continue
        for v0 in cands[cands < s0]:
            n_va = le(s0 - purge) - lt(v0)
            n_tr = le(v0 - purge)
            if n_va <= 0 or n_tr <= 0:
                continue
            k = n_tr + n_va + n_te
            err = abs(n_tr / k - shares[0]) + abs(n_va / k - shares[1]) + abs(n_te / k - shares[2])
            if best is None or err < best[0]:
                best = (err, v0, s0)
    _, v0, s0 = best
    tr = t + purge <= v0
    va = (t >= v0) & (t + purge <= s0)
    te = t >= s0
    k = int(tr.sum() + va.sum() + te.sum())
    rng = lambda m: [str(t[m].min().date()), str(t[m].max().date())] if m.any() else None
    info = {"rows": int(n), "kept_rows": k, "train_rows": int(tr.sum()), "val_rows": int(va.sum()),
            "test_rows": int(te.sum()), "shares_of_kept": [round(tr.sum() / k, 3), round(va.sum() / k, 3), round(te.sum() / k, 3)],
            "purged_rows": int(n - k), "train_range": rng(tr), "val_range": rng(va), "test_range": rng(te),
            "purge": str(purge)}
    return tr.values, va.values, te.values, info


def panel_ranges(months):
    """Cutoff ranges (train, val, test) of the 70/15/15 scheme on the buyer panel, for a `months` label window.
    Only cutoffs whose label window has closed by DATA_END are used."""
    c = pd.read_parquet(DATA / "panel_buyer_cpv_quarter.parquet", columns=["cutoff"]).cutoff
    c = c[(c >= FIRST_CUTOFF) & (c <= DATA_END - pd.DateOffset(months=months))]
    tr, va, te, info = chrono_blocks(c, pd.DateOffset(months=months))
    rng = lambda m: (str(c[m].min().date()), str(c[m].max().date()))
    return {"train": rng(tr), "val": rng(va), "test": rng(te), "info": info}
