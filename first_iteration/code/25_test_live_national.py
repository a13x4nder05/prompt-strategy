"""Step 25: live national history (Italy ANAC CIG, Poland BZP) on step 22's panel and test.

Step 22 tested national-only history from OpenTender (N_), which ends in 2024 and so needs a 24-month gap.
Steps 16b and 19b pull Italy and Poland straight from the national portals up to Nov 2026, so their
history needs no gap. This step builds that history for step 7's pairs (TED target, y12) and reruns
step 22's test with it, same model, splits, seeds and segments, so the two are directly comparable.

L_  live national history (Italy from 2018, Poland from 2021), from notices published before the cutoff:
      group level   L_calls_12, L_calls_36, L_all_36, L_direct_36 (direct awards + framework call-offs),
                    L_m_since_call, L_m_since_any, L_ends_next12 (national contracts ending in 12 months)
      buyer level   L_b_calls_12, L_b_all_12, L_b_all_36, L_b_m_since_call,
                    L_b_inst_36 (building works, maintenance, hospital IT), L_b_maint_ends_12 (IT only)
      L_covered     1 where the country's portal data covers the 12 months before the cutoff
                    (Italy from 2019-01, Poland from 2022-01); else the L_ columns are empty
    National buyers are linked to step 7's buyers (country + TED name) by tax ID: TED eForms notices carry
    both the ID and the name, and a national name that equals a panel name links too.
    The national rows include above-threshold tenders that are also on TED; the A_ features already see
    those, so L_ can only add what TED misses (below-threshold, direct, call-offs) or sees later.

Test: step 22's base (A + Bd + Br), + placebo (buyer), + N_ (24-month lag), + NF_ (12-month lag),
+ L_, + L_ + N_. Segments: step 22's, plus the same restricted to Italy and Poland.
Output: data/panel_live_national.parquet, results/new_signals/live_national_test.csv
Usage: python 25_test_live_national.py
"""
import importlib.util, pathlib, re, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from jsonl_io import read_jsonl  # noqa: E402

NAT, TED = ROOT / "data_raw/national", ROOT / "data_raw/ted_buyer"
RES = ROOT / "results/new_signals"
COVER_FROM = {"IT": pd.Timestamp("2019-01-01"), "PL": pd.Timestamp("2022-01-01")}
ID_LEN = {"IT": 11, "PL": 10}
M = 30.44


def load_mod(name, file):
    spec = importlib.util.spec_from_file_location(name, CODE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s7 = load_mod("s7", "07_build_buyer_panel.py")
norm_name = s7.norm_name


def norm_id(v, c):
    d = re.sub(r"\D", "", str(v or ""))
    n = ID_LEN[c]
    if c == "IT" and len(d) >= n:
        return d[-n:]
    return d if len(d) == n else None


def first(v):
    return v[0] if isinstance(v, list) and v else v


def groups(codes):
    return sorted({c[:4] if c.startswith("331") else "3300" for c in (str(x)[:8] for x in codes or [])
                   if c.startswith("331") or c == "33000000"})


def id_to_panel_buyer(panel_buyers):
    """national tax ID -> step 7 buyer key ('IT|<normalised TED name>')."""
    votes = {}
    for x in read_jsonl(TED / "ted_med_*.jsonl"):
        c = {"ITA": "IT", "POL": "PL"}.get(first(x.get("buyer-country")))
        if not c or not x.get("buyer-identifier"):
            continue
        bid, key = norm_id(first(x["buyer-identifier"]), c), f"{c}|{norm_name(first(x.get('buyer-name')))}"
        if bid and key in panel_buyers:
            votes.setdefault((c, bid), {}).setdefault(key, 0)
            votes[(c, bid)][key] += 1
    return {k: max(v, key=v.get) for k, v in votes.items()}


def load_events(panel_buyers):
    idmap = id_to_panel_buyer(panel_buyers)
    rows, names = [], {}
    for pat, c in (("it_cig_*.jsonl", "IT"), ("pl_bzp_*.jsonl", "PL")):
        for x in read_jsonl(NAT / pat):
            bid = norm_id(first(x.get("buyer-identifier")), c)
            g = groups(x.get("classification-cpv"))
            if not bid or not g:
                continue
            names.setdefault((c, bid), set()).add(f"{c}|{norm_name(first(x.get('buyer-name')))}")
            t = x.get("notice-type") or ""
            kind = "call" if t.startswith("cn-") else "direct" if t in ("veat", "callof") else "award" if t.startswith("can") else "other"
            ends = [e for e in x.get("contract-duration-end-date-lot") or [] if e]
            rows.append((c, bid, x.get("publication-date"), kind, g, min(ends) if ends else None, x.get("publication-number")))
    ev = pd.DataFrame(rows, columns=["country", "bid", "pub", "kind", "groups", "end", "pubno"]).drop_duplicates("pubno")
    # link: by ID through TED, else a national name that is a panel buyer name (only if unambiguous)
    name_link = {k: next(iter(v & panel_buyers)) for k, v in names.items() if len(v & panel_buyers) == 1}
    keys = list(zip(ev.country, ev.bid))
    ev["buyer"] = [idmap.get(k) or name_link.get(k) for k in keys]
    via_id = np.mean([k in idmap for k in set(keys)])
    print(f"national buyers {len(set(keys)):,}: linked by ID {via_id:.0%}, "
          f"linked at all {np.mean([(k in idmap) or (k in name_link) for k in set(keys)]):.0%}; "
          f"events linked {ev.buyer.notna().mean():.0%}", flush=True)
    ev = ev.dropna(subset=["buyer"])
    ev["pub"] = pd.to_datetime(ev.pub, errors="coerce")
    ev["end"] = pd.to_datetime(ev.end, errors="coerce")
    ev = ev.dropna(subset=["pub"])
    # institution precursors, buyer level
    inst = []
    for x in read_jsonl(NAT / "it_inst_*.jsonl"):
        bid = norm_id(x.get("buyer-identifier"), "IT")
        d = pd.to_datetime(x.get("publication-date"), errors="coerce")
        dur = x.get("duration-days")
        end = d + pd.Timedelta(days=dur) if dur and 0 < dur < 3650 and pd.notna(d) else pd.NaT
        inst.append(("IT", bid, d, x.get("family"), end))
    for x in read_jsonl(NAT / "pl_inst_*.jsonl"):
        inst.append(("PL", norm_id(first(x.get("buyer-identifier")), "PL"),
                     pd.to_datetime(x.get("publication-date"), errors="coerce"),
                     "maintenance" if any(str(c).startswith("50421") for c in x.get("classification-cpv") or []) else "other", pd.NaT))
    ins = pd.DataFrame(inst, columns=["country", "bid", "pub", "family", "end"])
    ins["buyer"] = [idmap.get(k) or name_link.get(k) for k in zip(ins.country, ins.bid)]
    ins = ins.dropna(subset=["buyer", "pub"])
    return ev, ins


def live_features(p, ev, ins):
    e = ev.explode("groups").rename(columns={"groups": "cpv4"}).reset_index(drop=True)
    ev = ev.reset_index(drop=True)
    ins = ins.reset_index(drop=True)
    out = []
    for c in sorted(p.cutoff.unique()):
        c = pd.Timestamp(c)
        q = p.loc[p.cutoff == c, ["pair", "buyer", "cpv4", "country", "cutoff"]].copy()
        cov = [cc for cc, t in COVER_FROM.items() if c >= t]
        past = e[e.pub < c]
        age = (c - past.pub).dt.days / M
        k = ["buyer", "cpv4"]
        calls = past[past.kind == "call"]
        f = pd.DataFrame({
            "L_calls_12": calls[age[calls.index] < 12].groupby(k).size(),
            "L_calls_36": calls[age[calls.index] < 36].groupby(k).size(),
            "L_all_36": past[age < 36].groupby(k).size(),
            "L_direct_36": past[(past.kind == "direct") & (age < 36)].groupby(k).size(),
            "L_m_since_call": age[calls.index].groupby([calls.buyer, calls.cpv4]).min(),
            "L_m_since_any": age.groupby([past.buyer, past.cpv4]).min()})
        en = past.dropna(subset=["end"])
        ahead = (en.end - c).dt.days / M
        f["L_ends_next12"] = en[(ahead >= 0) & (ahead < 12)].groupby(k).size()
        q = q.merge(f.reset_index(), on=k, how="left")
        pb = ev[ev.pub < c]
        ab = (c - pb.pub).dt.days / M
        cb = pb[pb.kind == "call"]
        b = pd.DataFrame({
            "L_b_calls_12": cb[ab[cb.index] < 12].groupby("buyer").size(),
            "L_b_all_12": pb[ab < 12].groupby("buyer").size(),
            "L_b_all_36": pb[ab < 36].groupby("buyer").size(),
            "L_b_m_since_call": ab[cb.index].groupby(cb.buyer).min()})
        ip = ins[ins.pub < c]
        ia = (c - ip.pub).dt.days / M
        b["L_b_inst_36"] = ip[ia < 36].groupby("buyer").size()
        ie = ip.dropna(subset=["end"])
        b["L_b_maint_ends_12"] = ie[(ie.family == "maintenance") & ((ie.end - c).dt.days / M).between(0, 12)].groupby("buyer").size()
        q = q.merge(b.reset_index(), on="buyer", how="left")
        q["L_covered"] = q.country.isin(cov).astype(float)
        cnt = [x for x in q.columns if x.startswith("L_") and "m_since" not in x and x != "L_covered"]
        q[cnt] = q[cnt].fillna(0)
        q.loc[q.L_covered == 0, [x for x in q.columns if x.startswith("L_") and x != "L_covered"]] = np.nan
        out.append(q.drop(columns=["buyer", "cpv4", "country"]))
    return pd.concat(out, ignore_index=True)


def run(p):
    base = [c for c in p if c.startswith(("A_", "Bd_"))] + [c for c in p if c.startswith("Br_") and p[c].notna().mean() > 0.3]
    N = [c for c in p if c.startswith("N_")]
    NF = [c for c in p if c.startswith("NF_")]
    L = [c for c in p if c.startswith("L_")]
    sets = {"base (A + all B)": base,
            "+ placebo (buyer)": base + [f"placebo_b{k}" for k in range(5)],
            "+ OpenTender national, 24-month lag (N)": base + N,
            "+ OpenTender national, 12-month lag (NF)": base + NF,
            "+ live national (L)": base + L,
            "+ live national + OpenTender (L + N)": base + L + N}
    rows = []
    s22 = load_mod("s22", "22_test_new_signals.py")
    for split, (t0, t1, s0, s1) in s22.SPLITS.items():
        tr = p[(p.cutoff >= t0) & (p.cutoff <= t1)]
        te = p[(p.cutoff >= s0) & (p.cutoff <= s1)]
        itpl = te.country.isin(["IT", "PL"])
        qb = te.A_buyer_calls_12m == 0
        segs = {"all": pd.Series(True, index=te.index), "quiet": te.A_calls_1y == 0, "quiet buyers": qb,
                "quiet buyers, national data": qb & (te.N_covered == 1),
                "IT+PL": itpl, "IT+PL quiet": itpl & (te.A_calls_1y == 0), "IT+PL quiet buyers": itpl & qb,
                "IT quiet buyers": (te.country == "IT") & qb, "PL quiet buyers": (te.country == "PL") & qb}
        for name, cols in sets.items():
            cols = [c for c in cols if tr[c].notna().any()]
            s = np.mean([HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                         min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype",
                         random_state=k).fit(tr[cols], tr.y12).predict_proba(te[cols])[:, 1] for k in range(3)], axis=0)
            for seg, m in segs.items():
                m = m.values
                y, sc = te.y12.values[m], s[m]
                if m.sum() < 100 or y.min() == y.max():
                    continue
                top = (pd.DataFrame({"y": y, "s": sc, "c": te.cutoff.values[m]})
                       .sort_values("s", ascending=False).groupby("c").head(500))
                rows.append(dict(test=split, segment=seg, model=name, rows=int(m.sum()), base_rate=y.mean(),
                                 auc=roc_auc_score(y, sc), avg_precision=average_precision_score(y, sc),
                                 precision_top500=top.y.mean()))
            print(split, name, [(r["segment"], round(r["avg_precision"], 4), round(r["auc"], 4))
                                for r in rows if r["test"] == split and r["model"] == name], flush=True)
    out = pd.DataFrame(rows)
    b = out[out.model == "base (A + all B)"].set_index(["test", "segment"])
    out["gain_ap"] = out.apply(lambda r: r.avg_precision - b.loc[(r.test, r.segment), "avg_precision"], axis=1)
    out["gain_auc"] = out.apply(lambda r: r.auc - b.loc[(r.test, r.segment), "auc"], axis=1)
    return out


if __name__ == "__main__":
    s22 = load_mod("s22", "22_test_new_signals.py")
    p = s22.load()
    pf = ROOT / "data" / "panel_live_national.parquet"
    if pf.exists() and "--rebuild" not in sys.argv:
        live = pd.read_parquet(pf)
    else:
        ev, ins = load_events(set(p.buyer.unique()))
        print(f"linked national events {len(ev):,}, buyers {ev.buyer.nunique():,}; inst {len(ins):,}", flush=True)
        live = live_features(p, ev, ins)
        live.to_parquet(pf, index=False)
    p = p.merge(live, on=["pair", "cutoff"], how="left")
    m = p[p.country.isin(["IT", "PL"]) & (p.L_covered == 1)]
    print("IT/PL covered rows with any national event in 36m:",
          m.groupby("country").L_b_all_36.apply(lambda s: (s > 0).mean()).round(3).to_dict(), flush=True)
    out = run(p)
    RES.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(RES / "live_national_test.csv", index=False)
    print(out.round(4).to_string())
