"""Export the 2027 outputs (steps 3-6) as compact JSON for the React dashboard in dashboard/.

    python run.py dashboard_data

Reads results/step5/ (tenders, company feed, graph), results/step6/ (briefs, backtest) and results/deals/, and writes
dashboard/public/data/:

- meta.json         headline numbers, lens counts, lookups (CPV groups, countries, signal kinds), backtest table
- tenders.json      one record per predicted tender (columnar), with its lens, scores, window, signals, bidders, value
- feed.json         the feed per company: company list plus (company, tender, role, relevance, expected value) rows
- (map) each tender's lat/lon: its buyer's geocoded TED address, else its most common NUTS 3 region, NUTS 2, country
- graph/b<i>.json   the knowledge graph around buyer i's tenders (nodes, edges, call briefs), loaded on demand

The lens is the deal type in the user's words:
  open_renewal  a buyer that calls often in the group, whose incumbent is unlikely to renew (deal type 1)
  new_field     a known medtech buyer calling in a group it never bought (deal type 2)
  new_buyer     a buyer new to medtech, or not yet in medtech (deal type 3)
  watch         probable calls that fit none of the three (incumbent strong, below threshold, own renewals)
"""
import json, re, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "public" / "data"


def _res(sub):
    from pipeline.common import RESULTS
    return RESULTS / sub


def _r(x, d=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def _col(s, d=3):
    return [_r(v, d) for v in s]


def _str(s):
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in s]


def _ranked(s, k=6):
    """'Name (0.06); Other (0.05)' -> [['Name', 0.06], ['Other', 0.05]]"""
    out = []
    if not isinstance(s, str):
        return out
    for part in s.split("; ")[:k]:
        m = re.match(r"^(.*) \(([\d.]+)\)$", part.strip())
        out.append([m.group(1), float(m.group(2))] if m else [part.strip(), None])
    return out


def _lens(dt):
    tags = []
    if "1 open renewal" in dt:
        tags.append("open_renewal")
    if dt.startswith("2"):
        tags.append("new_field")
    if "3 new buyer" in dt:
        tags.append("new_buyer")
    return tags or ["watch"]


def _window(w):
    if not isinstance(w, str):
        return None, None
    if w == "within 12 months":
        return "2026-12", "2027-11"
    m = re.match(r"(\d{4}-\d{2}) to (\d{4}-\d{2})", w)
    return (m.group(1), m.group(2)) if m else (None, None)


def _cadence(sig):
    m = re.search(r"buys about every (\d+) months", sig if isinstance(sig, str) else "")
    return int(m.group(1)) if m else None


def _last_call(sig):
    m = re.search(r"last call (\d{4}-\d{2})", sig if isinstance(sig, str) else "")
    return m.group(1) if m else None


# ---- map: each buyer at the label point of its most common NUTS 3 region (TED place of performance)
OTHER_POINTS = {"MD": (47.01, 28.86), "GE": (41.72, 44.79), "UA": (50.45, 30.52)}  # outside GISCO NUTS


def buyer_nuts3():
    """Most common NUTS 3 code per buyer over its TED medtech notices; cached in data/buyer_nuts3.parquet."""
    import glob
    from pipeline.panel import ISO3, norm_name
    raw = sorted(glob.glob(str(ROOT / "data_raw" / "ted_buyer" / "ted_med_*.jsonl")))
    cache = ROOT / "data" / "buyer_nuts3.parquet"
    if cache.exists() and raw and cache.stat().st_mtime > max(pathlib.Path(f).stat().st_mtime for f in raw):
        return pd.read_parquet(cache).set_index("buyer").nuts3
    first = lambda v: v[0] if isinstance(v, list) and v else v
    counts = {}
    for f in raw:
        with open(f) as fh:
            for line in fh:
                x = json.loads(line)
                name = norm_name(first(x.get("buyer-name")))
                cc = ISO3.get(first(x.get("buyer-country")))
                if not name or not cc:
                    continue
                for code in x.get("place-of-performance") or []:
                    if isinstance(code, str) and len(code) == 5 and code[:2].isalpha() and code[:3] not in ISO3:
                        k = (f"{cc}|{name}", code.replace("GR", "EL", 1))
                        counts[k] = counts.get(k, 0) + 1
                        break
    c = pd.Series(counts).rename_axis(["buyer", "nuts3"]).reset_index(name="n")
    c = c.sort_values("n", ascending=False).drop_duplicates("buyer")[["buyer", "nuts3"]]
    c.to_parquet(cache, index=False)
    return c.set_index("buyer").nuts3


def nuts_points():
    pts = {}
    for year in (2021, 2024):   # 2024 last, so it wins where both have the code
        p = ROOT / "data_raw" / "gisco" / f"NUTS_LB_{year}_4326.geojson"
        if p.exists():
            for f in json.loads(p.read_text())["features"]:
                q = f["properties"]
                if q.get("LAT") is None:   # some points carry only geometry
                    lon, lat = (f.get("geometry") or {}).get("coordinates") or (None, None)
                    if lat is None:
                        continue
                    q = {**q, "LAT": lat, "LON": lon}
                pts[q["NUTS_ID"]] = (round(q["LAT"], 4), round(q["LON"], 4), q["NAME_LATN"])
    return pts


def locate(t):
    """lat, lon, precision and place name per tender. Precision: address, postcode or city when the buyer's TED
    address was geocoded (pull_buyer_addresses, geocode_buyers), else nuts3, nuts2 or country centre."""
    pts = nuts_points()
    if not pts:
        print("no GISCO points: run `python run.py pull_nuts_points` for the map")
    geo_f = ROOT / "data" / "buyer_geo.parquet"
    geo = pd.read_parquet(geo_f).set_index("buyer") if geo_f.exists() else None
    if geo is None:
        print("no geocoded addresses: run pull_buyer_addresses and geocode_buyers to place buyers at their address")
    n3 = buyer_nuts3()
    out = []
    for b, n2, c in zip(t.buyer, t.nuts2, t.country):
        if geo is not None and b in geo.index:
            g = geo.loc[b]
            out.append((round(float(g.lat), 5), round(float(g.lon), 5), g.precision, str(g.place or "").split(",")[0]))
            continue
        for code, prec in ((n3.get(b), "nuts3"), (n2 if isinstance(n2, str) else None, "nuts2"), (c, "country")):
            if code and code in pts:
                out.append((pts[code][0], pts[code][1], prec, pts[code][2]))
                break
        else:
            ll = OTHER_POINTS.get(c)
            out.append((ll[0], ll[1], "country", c) if ll else (None, None, None, None))
    return out


def dashboard_data():
    s5, s6, sd = _res("step5"), _res("step6"), _res("deals")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "graph").mkdir(exist_ok=True)

    t = pd.read_csv(s5 / "step5_tenders_2027.csv", low_memory=False)
    b = pd.read_csv(s6 / "step6_briefs_2027.csv", low_memory=False,
                    usecols=["tender_id", "confidence", "value_median_eur", "value_low_eur", "value_high_eur",
                             "amount_range", "announced", "requirements", "procedure", "award"])
    t = t.merge(b, on="tender_id", how="left")
    t = t.sort_values("rank_score", ascending=False).reset_index(drop=True)
    t["group"] = t.cpv_group.str.split(" ").str[0].replace({"any": "any"})
    lens = [_lens(dt) for dt in t.deal_type]
    win = [_window(w) for w in t.expected_window]
    tidx = {tid: i for i, tid in enumerate(t.tender_id)}
    geo = locate(t)

    # buyers: how many predicted tenders each has (across groups) and its cadence in this group
    buyer_n = t.groupby("buyer").tender_id.transform("count")
    buyer_idx = {k: i for i, k in enumerate(pd.unique(t.buyer))}

    tenders = {
        "id": t.tender_id.tolist(),
        "bi": [buyer_idx[x] for x in t.buyer],
        "bn": t.buyer_name.tolist(),
        "c": t.country.tolist(),
        "n2": _str(t.nuts2),
        "lat": [g[0] for g in geo],
        "lon": [g[1] for g in geo],
        "geoP": [g[2] for g in geo],
        "region": [g[3] for g in geo],
        "g": t.group.tolist(),
        "dt": t.deal_type.tolist(),
        "lens": lens,
        "pre": [("no medtech notice yet" in dt) for dt in t.deal_type],
        "stage": t.stage.tolist(),
        "w0": [w[0] for w in win],
        "w1": [w[1] for w in win],
        "p6": _col(t.p_call_6m),
        "p12": _col(t.p_call_12m),
        "score": _col(t.rank_score),
        "keep": _col(t.p_incumbent_keeps_step3),
        "pNew": _col(t.p_new_supplier_wins),
        "sbr": _col(t.single_bid_rate),
        "ew": [None if pd.isna(v) else bool(v) if not isinstance(v, str) else v == "True" for v in t.early_warning],
        "inc": _str(t.incumbent_step3),
        "sig": [s.split(" | ") if isinstance(s, str) else [] for s in t.signals],  # one text per signal_kinds entry
        "sk": [s.split(",") if isinstance(s, str) else [] for s in t.signal_kinds],
        "nEv": [len(s.split()) if isinstance(s, str) else 0 for s in t.evidence_urls],
        "ctx": _str(t.context),
        "bid": [_ranked(s) for s in t.likely_bidders_step4],
        "win": [_ranked(s) for s in t.likely_winners_step3],
        "cad": [_cadence(s) for s in t.signals],
        "last": [_last_call(s) for s in t.signals],
        "bN": buyer_n.tolist(),
        "conf": _str(t.confidence),
        "v": _col(t.value_median_eur, 0),
        "vLo": _col(t.value_low_eur, 0),
        "vHi": _col(t.value_high_eur, 0),
        "amt": _str(t.amount_range),
        "pin": _str(t.announced),
        "req": _str(t.requirements),
        "proc": _str(t.procedure),
        "award": _str(t.award),
    }
    _dump(OUT / "tenders.json", tenders)

    # ---- feed per company
    f = pd.read_csv(s5 / "step5_company_feed_2027.csv", low_memory=False,
                    usecols=["supplier_name", "role", "tender_id", "relevance", "expected_value", "supplies_buyer"])
    f = f[f.tender_id.isin(tidx)]
    names = f.supplier_name.value_counts()
    comp = names.index.tolist()
    cidx = {n: i for i, n in enumerate(comp)}
    nodes = pd.read_parquet(s5 / "graph_nodes.parquet")
    cn = nodes[nodes.label == "Company"]
    name_to_key = dict(zip(cn.name, cn.id))
    eud = {r.id: json.loads(r.attrs).get("eudamed_registered", False) for r in cn.itertuples()}
    home = {}  # the country a company wins most in, from the feed
    hc = f.assign(c=f.tender_id.str.split("|").str[1]).groupby(["supplier_name", "c"]).size().reset_index(name="n")
    for r in hc.sort_values("n").itertuples():
        home[r.supplier_name] = r.c
    feed = {
        "companies": [[n, name_to_key.get(n), bool(eud.get(name_to_key.get(n), False)), home.get(n)] for n in comp],
        "c": [cidx[n] for n in f.supplier_name],
        "t": [tidx[x] for x in f.tender_id],
        "own": [r == "own renewal (incumbent)" for r in f.role],
        "rel": _col(f.relevance, 4),
        "ev": _col(f.expected_value, 4),
        "sup": [None if pd.isna(v) else bool(v) if not isinstance(v, str) else v == "True" for v in f.supplies_buyer],
    }
    _dump(OUT / "feed.json", feed)

    # ---- graph shards
    edges = pd.read_parquet(s5 / "graph_edges.parquet")
    edges = edges[~edges.type.isin(["HAS_BRIEF", "SUBCLASS_OF"])]
    nodes = nodes[nodes.label != "CallBrief"].set_index("id")
    briefs = {}
    with open(s6 / "step6_briefs_2027.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            briefs[r["tender_id"]] = [
                {"f": x["field"], "t": x["text"], "lv": x.get("level"), "ex": x.get("example"),
                 "src": [s.get("pubno") or s.get("url") for s in x.get("sources", [])][:4]}
                for x in r["lines"]]
    keep_attrs = {
        "Notice": ("source", "url", "date", "notice_kind"), "Signal": ("kind",), "Buyer": ("country", "nuts2"),
        "Company": ("eudamed_registered",), "Context": ("source", "text", "url"), "Region": ("level",),
        "PredictedTender": ("deal_type", "p_call_12m"), "CPV": (), "Amount": (),
    }
    # one shard per buyer: its tenders, their signals and notices, the companies around them, its suppliers
    tender_buyer = dict(zip(t.tender_id, "B|" + t.buyer))
    sig_tender = edges[edges.type == "TRIGGERED_BY"].set_index("dst").src.to_dict()
    src, dst = edges.src, edges.dst
    owner = pd.Series(None, index=edges.index, dtype=object)
    owner[src.str.startswith("B|")] = src
    for col in (src, dst):
        m = owner.isna() & col.str.startswith("T|")
        owner[m] = col[m].map(tender_buyer)
    m = owner.isna() & src.str.startswith("S|")
    owner[m] = src[m].map(sig_tender).map(tender_buyer)
    edges = edges.assign(owner=owner).dropna(subset=["owner"])
    rank = edges["attrs"].str.extract(r'"rank": ([\d.]+)')[0].astype(float)
    wins = edges["attrs"].str.extract(r'"wins": ([\d.]+)')[0].astype(float)
    edges = edges[~((edges.type == "RELEVANT_TO") & (rank > 10))]
    bf = edges[edges.type == "BOUGHT_FROM"].assign(w=wins).sort_values("w", ascending=False)
    edges = pd.concat([edges[edges.type != "BOUGHT_FROM"], bf.groupby("owner").head(25).drop(columns="w")])
    for old in (OUT / "graph").glob("*.json"):
        old.unlink()
    for bkey, ec in edges.groupby("owner"):
        ids = [i for i in pd.unique(pd.concat([ec.src, ec.dst])) if i in nodes.index]
        ix = {i: k for k, i in enumerate(ids)}
        ns = []
        for i, r in zip(ids, nodes.loc[ids].itertuples()):
            a = json.loads(r.attrs) if r.attrs else {}
            a = {k: a[k] for k in keep_attrs.get(r.label, ()) if k in a and a[k] is not None}
            ns.append([i, r.label, r.name, a] if a else [i, r.label, r.name])
        es = []
        for e in ec.itertuples():
            if e.src not in ix or e.dst not in ix:
                continue
            a = json.loads(e.attrs) if e.attrs and e.attrs != "{}" else None
            if a:
                a = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}
            es.append([ix[e.src], e.type, ix[e.dst], a] if a else [ix[e.src], e.type, ix[e.dst]])
        bi = buyer_idx.get(bkey[2:])
        if bi is None:
            continue
        br = {tid: briefs[tid] for tid in t.tender_id[t.buyer == bkey[2:]] if tid in briefs}
        _dump(OUT / "graph" / f"b{bi}.json", {"nodes": ns, "edges": es, "briefs": br})
    shards = list((OUT / "graph").glob("*.json"))
    sizes = {"n": len(shards), "maxMB": round(max(p.stat().st_size for p in shards) / 1e6, 2),
             "totalMB": round(sum(p.stat().st_size for p in shards) / 1e6, 1)}

    # ---- meta: headline numbers, lookups, backtest
    s5sum = json.loads((s5 / "step5_summary.json").read_text())
    s6sum = json.loads((s6 / "step6_summary.json").read_text())
    dsum = json.loads((sd / "deals_summary.json").read_text())
    groups = (t[["group", "cpv_group"]].drop_duplicates().sort_values("group")
              .assign(label=lambda d: d.cpv_group.str.split(" ", n=1).str[1]))
    bt = []
    for subset in ("buyer has calls in group", "no own calls in group", "all"):
        for field, label in s6sum["fields"].items():
            r = s6sum["test"].get(f"{subset} | {field}")
            if r:
                bt.append({"subset": subset, "field": field, "label": label,
                           "brief": r.get(s6sum["chosen"]), "baseline": r.get("country x group baseline"),
                           "n": s6sum["test_n"].get(f"{subset} | {field}", {}).get(s6sum["chosen"])})
    lens_counts = {}
    for tags in lens:
        for x in tags:
            lens_counts[x] = lens_counts.get(x, 0) + 1
    meta = {
        "cutoff": s5sum["cutoff"],
        "counts": {"tenders": len(t), "buyers": int(t.buyer.nunique()), "companies": len(comp),
                   "feedRows": int(len(f)), "nodes": s5sum["nodes"], "edges": s5sum["edges"],
                   "briefs": s6sum["briefs_2027"]},
        "lens": lens_counts,
        "dealTypes": t.deal_type.value_counts().to_dict(),
        "groups": [[r.group, r.label] for r in groups.itertuples()],
        "signalKinds": s5sum["traceability"]["signal_kinds"],
        "traceability": {k: v for k, v in s5sum["traceability"].items() if k != "signal_kinds"},
        "backtest": bt,
        "backtestWindow": s6sum["blocks"]["test"],
        "models": {
            "newCategory": dsum["type2_new_group_model"]["model"],
            "newCategoryBaseline": dsum["type2_new_group_model"]["baseline_country_popularity"],
            "newBuyers": dsum["type3_new_buyers"]["step11_pair_model_on_new_buyers"],
            "thresholds": dsum["thresholds"],
        },
        "shards": sizes,
    }
    _dump(OUT / "meta.json", meta)
    total = sum(p.stat().st_size for p in OUT.rglob("*.json")) / 1e6
    print(f"dashboard data: {len(t)} tenders, {len(comp)} companies, {len(f)} feed rows, "
          f"{sizes['n']} graph shards (largest {sizes['maxMB']} MB); {total:.1f} MB in {OUT.relative_to(ROOT)}")


def _dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
