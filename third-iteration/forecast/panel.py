"""Monthly buyer x CPV-group panel for medtech call forecasting.

Unit: one row per (pair = buyer x 4-digit medtech CPV group, cutoff month m). The cutoff is the first day of
month m. Every feature uses notices published in months < m only. Targets look at months m, m+1, ...

Input: final/first_iteration/data/ted_buyer_notices.parquet (TED medtech notices Nov 2016 - Nov 2026, built by
final/first_iteration/pipeline/panel.py). Buyer key = country | normalised name.

Compared with the first iteration's quarterly panel, the timing signal is kept at monthly resolution:
individual monthly call lags, same-calendar-month counts over the past five years ("seasonality"), award
anniversaries, and known contract end dates placed on the month they fall in relative to the cutoff.

Output: third-iteration/data/panel/m=YYYY-MM.parquet, plus notices.parquet and pairs.parquet indexes.
"""
import argparse
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "final" / "first_iteration" / "data" / "ted_buyer_notices.parquet"
OUT = ROOT / "third-iteration" / "data"
PANEL = os.environ.get("PANEL", "panel")
M0 = pd.Period("2016-11", "M")
UNIVERSE_MONTHS = 72          # a pair enters the panel at m if it had any notice in [m-72, m)
HORIZON = 12                  # the label records the month of the first call within m .. m+11
KINDS = ("call", "award", "pin", "change", "direct")


def month_index(ts):
    p = pd.PeriodIndex(pd.to_datetime(ts), freq="M")
    return (p.year - M0.year) * 12 + (p.month - M0.month)


def load():
    d = pd.read_parquet(SRC)
    d["m"] = month_index(d.pub)
    d = d[d.m >= 0].reset_index(drop=True)
    d["nid"] = np.arange(len(d))
    sub = d.subtype.fillna("").astype(str)
    d["kind2"] = np.select(
        [(d.kind == "pin") & sub.isin(["1", "2", "3"]), (d.kind == "pin") & sub.isin(["4", "5", "6"]),
         (d.kind == "pin") & sub.isin(["7", "8", "9", "10", "11"]), sub.isin(["E1", "E2"]),
         (d.kind == "change") & (sub == "38")],
        ["pin_plain", "pin_tl", "pin_cfc", "consult", "modif"], "")
    e = d[["nid", "buyer", "groups", "m", "kind", "kind2"]].explode("groups").rename(columns={"groups": "cpv4"})
    e = e.dropna(subset=["cpv4"])
    pairs = e[["buyer", "cpv4"]].drop_duplicates().sort_values(["buyer", "cpv4"]).reset_index(drop=True)
    pairs["pid"] = np.arange(len(pairs))
    e = e.merge(pairs, on=["buyer", "cpv4"])
    return d, e, pairs


def dense(e, key, n, months, kind=None):
    s = e if kind is None else e[(e.kind == kind) | (e.kind2 == kind)]
    s = s.drop_duplicates([key, "nid"])
    a = np.zeros((n, months), dtype=np.float32)
    np.add.at(a, (s[key].to_numpy(), s.m.to_numpy()), 1)
    return a


def last_before(a):
    """last[p, m] = latest month index < m with a[p, idx] > 0, else -999."""
    idx = np.where(a > 0, np.arange(a.shape[1])[None, :], -999)
    last = np.maximum.accumulate(idx, axis=1)
    return np.concatenate([np.full((a.shape[0], 1), -999), last[:, :-1]], axis=1)


def median_gap(calls):
    """median gap (months, gaps > 1 month) between distinct call months, using calls before m."""
    p, m = np.nonzero(calls > 0)
    df = pd.DataFrame({"p": p, "m": m}).sort_values(["p", "m"])
    df["gap"] = df.groupby("p").m.diff()
    df.loc[df.gap <= 1, "gap"] = np.nan
    df["med"] = df.groupby("p").gap.transform(lambda s: s.expanding().median())
    out = np.full(calls.shape, np.nan, dtype=np.float32)
    # value known from month after the call
    ok = df.m + 1 < calls.shape[1]
    out[df.p[ok].to_numpy(), (df.m[ok] + 1).to_numpy()] = df.med[ok].to_numpy()
    return pd.DataFrame(out).ffill(axis=1).to_numpy(dtype=np.float32)


def lags(a, m, monthly, binned_to, width=3):
    """monthly lags 1..monthly, then sums over bins of `width` months up to `binned_to`."""
    cols, names = [], []
    for k in range(1, monthly + 1):
        cols.append(a[:, m - k] if m - k >= 0 else np.zeros(a.shape[0], np.float32))
        names.append(f"L{k}")
    for lo in range(monthly + 1, binned_to + 1, width):
        hi = min(lo + width - 1, binned_to)
        s0, s1 = max(m - hi, 0), max(m - lo + 1, 0)
        cols.append(a[:, s0:s1].sum(axis=1))
        names.append(f"L{lo}_{hi}")
    return np.stack(cols, 1), names


def seasonal(a, m, ks=range(12), years=5):
    """for each future month m+k, how many of the past `years` years had activity in that calendar month."""
    cols = []
    for k in ks:
        idx = [m + k - 12 * j for j in range(1, years + 1) if m + k - 12 * j >= 0]
        cols.append((a[:, idx] > 0).sum(axis=1).astype(np.float32) if idx else np.zeros(a.shape[0], np.float32))
    return np.stack(cols, 1)


def window(a, m, lo, hi):
    """sum of a over months [m-hi, m-lo)"""
    return a[:, max(m - hi, 0):max(m - lo, 0)].sum(axis=1)


def build(months_out=None):
    d, e, pairs = load()
    M = int(d.m.max()) + 1     # months with data; index M is the live cutoff (no data yet)
    MX = M + 1
    P = len(pairs)
    buyers = pd.Index(pairs.buyer.unique())
    pairs["bid"] = buyers.get_indexer(pairs.buyer)
    e["bid"] = buyers.get_indexer(e.buyer)
    B = len(buyers)
    A = {k: dense(e, "pid", P, MX, k) for k in KINDS}
    anyn = dense(e, "pid", P, MX)
    BA = {k: dense(e, "bid", B, MX, k) for k in ("call", "pin", "award")}
    SUB = ("pin_plain", "pin_tl", "pin_cfc", "consult", "modif")
    A.update({k: dense(e, "pid", P, MX, k) for k in SUB})
    BA.update({k: dense(e, "bid", B, MX, k) for k in SUB})
    groups = sorted(pairs.cpv4.unique())
    pairs["gid"] = pd.Index(groups).get_indexer(pairs.cpv4)
    country = pairs.buyer.str.split("|").str[0]
    pairs["country"] = country
    cc = pd.Index(sorted(country.unique()))
    pairs["cid"] = cc.get_indexer(country)
    # market-level calls by (country, cpv4) and cpv4
    cg = pairs.cid.to_numpy() * len(groups) + pairs.gid.to_numpy()
    MKT = np.zeros((len(cc) * len(groups), MX), np.float32)
    np.add.at(MKT, cg, A["call"])

    last = {k: last_before(A[k]) for k in ("call", "award", "pin", "pin_plain", "pin_tl", "pin_cfc", "consult")}
    last_any = last_before(anyn)
    medgap = median_gap(A["call"])
    first_seen = np.where(anyn.cumsum(1) > 0, 1, 0)
    first_seen_m = np.argmax(first_seen, axis=1)

    # notice-level attributes per pair: framework / eu funds / single bid / value (as of the notice month)
    nd = d.set_index("nid")
    ep = e.drop_duplicates(["pid", "nid"]).join(nd[["framework", "eu_funds", "single_bid", "value"]], on="nid")
    # contract ends: (pair, pub month, end month)
    ends = d[d.kind.isin(["award", "call"])][["nid", "m", "ends"]].explode("ends").dropna(subset=["ends"])
    ends["em"] = month_index(ends.ends)
    ends = ends.drop_duplicates(["nid", "em"]).merge(e.drop_duplicates(["pid", "nid"])[["nid", "pid"]], on="nid")
    ends = ends.drop_duplicates(["pid", "em", "m"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / PANEL).mkdir(exist_ok=True)
    pairs.to_parquet(OUT / "pairs.parquet")
    d.drop(columns=["winners", "winner_ids"]).to_parquet(OUT / "notices.parquet")
    e[["nid", "pid", "m", "kind"]].to_parquet(OUT / "events.parquet")

    pb = pairs.bid.to_numpy()
    targets = range(12, MX) if months_out is None else months_out
    for m in targets:
        active = (last_any[:, m] >= m - UNIVERSE_MONTHS) & (last_any[:, m] >= 0)
        ids = np.flatnonzero(active)
        if not len(ids):
            continue
        cols, names = [], []

        def add(x, n):
            x = np.asarray(x, dtype=np.float32)
            if x.ndim == 1:
                x = x[:, None]
                n = [n]
            cols.append(x[ids] if x.shape[0] == P else x)
            names.extend(n)

        x, nm = lags(A["call"], m, 15, 60)
        add(x, [f"call_{n}" for n in nm])
        x, nm = lags(A["award"], m, 0, 60)
        add(x, [f"award_{n}" for n in nm])
        x, nm = lags(A["pin"], m, 6, 24)
        add(x, [f"pin_{n}" for n in nm])
        for k in SUB:
            for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 24)):
                add(window(A[k], m, lo, hi), f"{k}_{lo}_{hi}m")
            add(window(BA[k], m, 0, 6)[pb], f"buyer_{k}_6m")
        for k in ("pin_plain", "pin_tl", "pin_cfc", "consult"):
            v = (m - last[k][:, m]).astype(np.float32)
            v[last[k][:, m] < 0] = np.nan
            add(v, f"since_{k}")
        add(window(A["change"], m, 0, 3), "change_3m")
        add(window(A["change"], m, 0, 12), "change_12m")
        add(window(A["direct"], m, 0, 12), "direct_12m")
        add(window(A["direct"], m, 0, 999), "direct_all")
        add(window(A["call"], m, 0, 999), "call_all")
        add(window(A["award"], m, 0, 999), "award_all")
        add(window(A["pin"], m, 0, 999), "pin_all")
        add(seasonal(A["call"], m), [f"call_seas_k{k}" for k in range(12)])
        add(seasonal(A["award"], m), [f"award_seas_k{k}" for k in range(12)])
        years_with_call = np.stack([window(A["call"], m, 12 * j, 12 * j + 12) > 0 for j in range(5)], 1).sum(1)
        add(years_with_call, "call_years_of_5")
        for k, nmk in (("call", "since_call"), ("award", "since_award"), ("pin", "since_pin")):
            v = (m - last[k][:, m]).astype(np.float32)
            v[last[k][:, m] < 0] = np.nan
            add(v, nmk)
        add((m - last_any[:, m]).astype(np.float32), "since_any")
        add(m - first_seen_m, "pair_age")
        add(medgap[:, m], "median_gap")
        sc = (m - last["call"][:, m]).astype(np.float32)
        sc[last["call"][:, m] < 0] = np.nan
        mg = medgap[:, m]
        add(sc / mg, "dueness")
        add(mg - sc, "due_in")
        # known contract ends, by month relative to the cutoff
        en = ends[(ends.m < m) & (ends.em >= m - 3) & (ends.em < m + 13)]
        E = np.zeros((P, 16), np.float32)
        np.add.at(E, (en.pid.to_numpy(), (en.em - m + 3).to_numpy()), 1)
        add(E, [f"end_k{k}" for k in range(-3, 13)])
        bend = en[(en.em >= m)].drop_duplicates(["nid", "em"])
        bb = pb[bend.pid.to_numpy()]
        for lo, hi in ((0, 3), (3, 6), (6, 13)):
            sel = (bend.em.to_numpy() - m >= lo) & (bend.em.to_numpy() - m < hi)
            add(np.bincount(bb[sel], minlength=B)[pb], f"buyer_end_{lo}_{hi}m")
        ek = ends[ends.m < m]
        add(np.bincount(ek.pid, minlength=P), "ends_known")
        fut = ek[ek.em >= m - 3].groupby("pid").em.min()
        v = np.full(P, np.nan, np.float32)
        v[fut.index.to_numpy()] = fut.to_numpy() - m
        add(v, "months_to_end")
        # pair attributes from past notices
        pe = ep[ep.m < m]
        g = pe.groupby("pid")
        for col, fn, name in (("framework", "last", "framework_last"), ("eu_funds", "max", "eu_funds_any"),
                              ("single_bid", "mean", "single_bid_rate")):
            s = g[col].agg(fn)
            v = np.full(P, np.nan, np.float32)
            v[s.index.to_numpy()] = s.to_numpy(dtype=np.float32)
            add(v, name)
        s = pe[pe.kind == "call"].groupby("pid").value.median()
        v = np.full(P, np.nan, np.float32)
        v[s.index.to_numpy()] = np.log1p(s.clip(lower=0).to_numpy(dtype=np.float32))
        add(v, "call_value_log")
        # buyer level
        for k in ("call", "pin", "award"):
            x, nm = lags(BA[k], m, 3, 12, width=9 if k != "call" else 3)
            add(x[pb], [f"buyer_{k}_{n}" for n in nm])
        add(window(BA["call"], m, 0, 36)[pb], "buyer_call_36m")
        add(seasonal(BA["call"], m, ks=range(6))[pb], [f"buyer_call_seas_k{k}" for k in range(6)])
        act = (window(anyn, m, 0, 36) > 0).astype(np.float32)
        nact = np.bincount(pb, weights=act, minlength=B)
        add(nact[pb], "buyer_groups_active")
        other = window(BA["call"], m, 0, 3)[pb] - window(A["call"], m, 0, 3)
        add(other, "buyer_other_calls_3m")
        # market
        add(window(MKT, m, 0, 12)[cg], "mkt_country_group_12m")
        add(window(MKT, m, 0, 3)[cg], "mkt_country_group_3m")
        add(seasonal(MKT, m, ks=range(3))[cg], [f"mkt_seas_k{k}" for k in range(3)])
        add(pairs.gid.to_numpy(), "cpv4_id")
        add(pairs.cid.to_numpy(), "country_id")
        add(np.full(P, (M0 + m).month), "cal_month")

        X = pd.DataFrame(np.concatenate(cols, 1), columns=names)
        X.insert(0, "pid", ids.astype(np.int32))
        X.insert(1, "m", np.int16(m))
        # labels: month offset of first call in m..m+11 (12 = none), -1 if follow-up incomplete
        fut_calls = A["call"][ids, m:m + HORIZON] > 0
        has = fut_calls.any(1)
        first = np.where(has, fut_calls.argmax(1), HORIZON)
        avail = M - m  # months of follow-up in data (last month counted as observed)
        first = np.where(has | (avail >= HORIZON), first, -1)
        X["first_k"] = first.astype(np.int8)
        X["follow"] = np.int8(min(avail, HORIZON))
        X.to_parquet(OUT / PANEL / f"m={(M0 + m).strftime('%Y-%m')}.parquet", index=False)
        print((M0 + m).strftime("%Y-%m"), len(X), f"pos12={np.mean(has):.3f}", flush=True)
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=None, help="first cutoff YYYY-MM")
    a = ap.parse_args()
    months = None
    if a.start:
        months = range((pd.Period(a.start, "M") - M0).n, (pd.Period("2026-12", "M") - M0).n + 1)
    build(months)
