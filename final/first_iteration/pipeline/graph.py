"""Whiteboard step 5: build the output as a knowledge graph (after TenderKG, Mokhtari et al. 2026).

The board: "Write everything into a knowledge graph so each company can see its predicted tenders, why they were
predicted, and who else is likely to bid. Nodes: buyers, predicted tenders, lots, CPV codes, companies, signals,
documents. Edges: likely buys from, incumbent of, relevant to, triggered by signal. Output: a feed per company:
predicted tender, window, probability, competitors, evidence links."

TenderKG (arXiv 2608.14066) has 12 entity types (Company, Tender, Lot, CPV, NAF, Contract Type, Legal Form,
Staffing Range, Department, Region, City, Amount); buyers are Companies in a buyer role. Its paper gives no
relation list in the text, no export format and no benchmark protocol or numbers, so the schema here keeps its
node types where our data has them and adds the ones prediction needs:

  Node label        id                          from
  Company           C|<supplier key>            step 3 and 4 suppliers (role: supplier), EUDAMED flag
  Buyer             B|<buyer key>               TED buyers (TenderKG: Company in the buyer role)
  PredictedTender   T|<buyer key>#<group>       steps 2-3 pairs (p >= 0.3) and the deal types 2-3
  CPV               CPV|<group>                 4-digit medtech groups under CPV|33
  Region            R|<NUTS2> / R|<country>     buyer location (TenderKG: Region / Department)
  Signal            S|<tender>|<kind>           why the tender was predicted (one per tender and kind)
  Context           X|<source>|<key>            country-level priors: COCIR equipment age, RRF projects
  Notice            N|<publication number>      the evidence: TED notices and challenge-data notices, with URL
  Amount            A|<range>                   TenderKG amount ranges (added by step 6 from the call brief)
  CallBrief         CB|<tender>                 added by step 6

  Edge type         from -> to                  attributes
  ISSUES            Buyer -> PredictedTender    deal type, window, p_call_6m, p_call_12m
  IN_CPV            PredictedTender -> CPV
  SUBCLASS_OF       CPV -> CPV
  LOCATED_IN        Buyer -> Region, Region -> Region
  TRIGGERED_BY      PredictedTender -> Signal   strength (what the signal says)
  EVIDENCED_BY      Signal -> Notice
  HAS_CONTEXT       PredictedTender -> Context
  INCUMBENT_OF      Company -> PredictedTender  p_keep (step 3)
  LIKELY_WINS       Company -> PredictedTender  p_win, rank (step 3 link model, top 10)
  RELEVANT_TO       Company -> PredictedTender  relevance, rank, reason (step 4, top 10)
  BOUGHT_FROM       Buyer -> Company            wins, last win, groups (TED eForms + OpenTender history)
  FUNDED_BY         Buyer -> Context            an RRF health project page names the buyer
  HAS_AMOUNT, HAS_BRIEF                         step 6

Outputs (results/step5/):
  graph_nodes.parquet, graph_edges.parquet   the whole graph (id, label, name, attributes as JSON)
  neo4j/                                     the same as Neo4j bulk-import CSVs (one file per label and type)
  step5_tenders_2027.csv                     one row per predicted tender: window, p, signals, evidence URLs,
                                             incumbent, competitors. `signals` holds one text per kind in
                                             `signal_kinds`, joined with " | " (texts themselves contain "; ")
  step5_company_feed_2027.csv                the feed per company: its opportunities (not incumbent) and its own
                                             renewals, each with window, p, competitors and evidence links. One row
                                             per company x tender x role; expected_value = p_call_12m x relevance,
                                             empty for own renewals (they have no relevance)
  step5_summary.json                         graph size and traceability checks
Buyer and company names only; no contact details (dataset terms)."""
import json, re
import numpy as np
import pandas as pd
from . import common, feed, panel
from . import incumbents as inc

OUT = common.RESULTS / "step5"
CUT = pd.Timestamp("2026-12-01")
TED_URL = "https://ted.europa.eu/en/notice/-/detail/{}"
COUNTRY_NAMES = {"Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Cyprus": "CY", "Czechia": "CZ",
                 "Czech Republic": "CZ", "Denmark": "DK", "Estonia": "EE", "Finland": "FI", "France": "FR",
                 "Germany": "DE", "Greece": "EL", "Hungary": "HU", "Ireland": "IE", "Italy": "IT", "Latvia": "LV",
                 "Lithuania": "LT", "Luxembourg": "LU", "Malta": "MT", "Netherlands": "NL", "Poland": "PL",
                 "Portugal": "PT", "Romania": "RO", "Slovakia": "SK", "Slovenia": "SI", "Spain": "ES", "Sweden": "SE"}
AMOUNT_RANGES = [(0, 1e4, "very low (<10k)"), (1e4, 5e4, "low (10k-50k)"), (5e4, 1e5, "medium low (50k-100k)"),
                 (1e5, 3e5, "medium (100k-300k)"), (3e5, 5e5, "medium high (300k-500k)"), (5e5, 1e6, "high (500k-1M)"),
                 (1e6, 5e6, "very high (1M-5M)"), (5e6, np.inf, "major (>5M)")]   # TenderKG's six, plus two above 1M


def log(*a):
    inc.log(*a)


PREFIX = re.compile(r"^[A-Z]{2}_")


def display(name):
    """OpenTender display names can carry a country prefix ("DE_Dräger Schweiz AG"); drop it for display."""
    return PREFIX.sub("", name).strip() if isinstance(name, str) else name


def amount_range(v):
    if v is None or not np.isfinite(v) or v <= 0:
        return None
    return next(lab for lo, hi, lab in AMOUNT_RANGES if lo <= v < hi)


class G:
    """Collects nodes and edges; ids are unique, repeated nodes keep the first."""

    def __init__(self):
        self.nodes, self.edges, self.seen = [], [], set()

    def node(self, nid, label, name, **attr):
        if nid not in self.seen:
            self.seen.add(nid)
            self.nodes.append({"id": nid, "label": label, "name": name, **attr})
        return nid

    def edge(self, src, typ, dst, **attr):
        self.edges.append({"src": src, "type": typ, "dst": dst, **attr})

    def frames(self):
        n = pd.DataFrame(self.nodes)
        e = pd.DataFrame(self.edges).drop_duplicates(["src", "type", "dst"])
        return n, e


# ---------------- inputs ----------------
def load_tenders():
    """The predicted tenders: every step-3 pair (p12 >= 0.3) plus the deals of types 2 and 3."""
    R = common.RESULTS
    t = pd.read_csv(R / "step3" / "step3_tenders_2027.csv")
    d = pd.read_csv(R / "deals" / "deals_2027.csv")
    p = pd.read_parquet(common.DATA / "panel_buyer_cpv_quarter.parquet",
                        filters=[("cutoff", "==", CUT)])
    key = p.drop_duplicates(["country", "buyer_name", "cpv4"]).set_index(["country", "buyer_name", "cpv4"]).buyer
    t["cpv4"] = t.cpv_group.str[:4]
    t["buyer"] = [key.get((c, b, g)) for c, b, g in zip(t.country, t.buyer_name, t.cpv4)]
    t = t.dropna(subset=["buyer"])
    d["cpv4"] = np.where(d.cpv_group.fillna("any").str[:4].str.isdigit(), d.cpv_group.fillna("").str[:4], "33")
    both = d.groupby(["buyer", "cpv4"]).deal_type.transform(lambda s: " + ".join(sorted(set(s))))
    d = d.assign(deal_type=both).drop_duplicates(["buyer", "cpv4"])
    t = t.merge(d[["buyer", "cpv4", "deal_type", "deal_score", "why", "market_leaders", "buyer_suppliers_in_group",
                   "possible_earlier_name"]], on=["buyer", "cpv4"], how="left")
    extra = d[~d.set_index(["buyer", "cpv4"]).index.isin(t.set_index(["buyer", "cpv4"]).index)].copy()
    extra["stage"] = "new " + np.where(extra.deal_type.str.startswith("2"), "category", "buyer")
    t = pd.concat([t, extra], ignore_index=True)
    t["tender_id"] = "T|" + t.buyer + "#" + t.cpv4
    fill = pd.Series(np.select([t.stage == "incumbent renewal", t.stage == "outstanding"],
                               ["incumbent renewal (watch)", "outstanding, incumbent strong (watch)"],
                               "watch (below threshold)"), index=t.index)
    t["deal_type"] = t.deal_type.fillna(fill)
    t.loc[t.cpv_group.isna() | (t.cpv4 == "33"), "cpv_group"] = "any medtech"
    return t.drop_duplicates("tender_id").reset_index(drop=True), p.set_index("pair")


def notice_frame():
    n = pd.read_parquet(common.DATA / "ted_buyer_notices.parquet",
                        columns=["pubno", "pub", "kind", "subtype", "buyer", "groups", "title", "ends", "eu_funds",
                                 "framework", "winners"])
    return n[n.pub < CUT]


def institution_notices():
    """Latest health building / maintenance / medical-IT notice per buyer (evidence for pre-medtech leads)."""
    rows = []
    for f in sorted((common.ROOT / "data_raw" / "ted_inst").glob("ted_inst_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                x = json.loads(line)
                b = panel.norm_name(panel.first(x.get("buyer-name")))
                c = panel.ISO3.get(panel.first(x.get("buyer-country")))
                if not b or not c:
                    continue
                cp = x.get("classification-cpv") or []
                fam = ("building" if any(s.startswith("45215") for s in cp) else
                       "maintenance" if any(s.startswith("50421") for s in cp) else "medical IT")
                rows.append((c + "|" + b, x.get("publication-number"), (x.get("publication-date") or "")[:10], fam,
                             panel.first(x.get("title-proc"))))
    i = pd.DataFrame(rows, columns=["buyer", "pubno", "pub", "family", "title"])
    i["pub"] = pd.to_datetime(i.pub, errors="coerce")
    i = i[i.pub < CUT].sort_values("pub")
    return i.groupby("buyer").tail(1).set_index("buyer")


def challenge_notices():
    ch = pd.read_parquet(feed.CH, columns=["notice_ref", "url", "notice_type", "published_at", "source", "country",
                                           "buyer_name", "cpv_codes", "title", "ted_fields"])
    ch["groups"] = ch.cpv_codes.apply(lambda cs: sorted({("3300" if c == "33000000" else c[:4])
                                                        for c in (cs if cs is not None else [])
                                                        if c.startswith("331") or c == "33000000"}))
    ch = ch[ch.groups.str.len() > 0].copy()
    ch["subtype"] = ch.ted_fields.fillna("").str.extract(r'"notice_subtype"\s*:\s*"?([A-Z0-9]+)', expand=False)
    ch["country"] = ch.country.replace(feed.ISO_FIX)
    ch["buyer"] = ch.country.fillna("XX") + "|" + ch.buyer_name.apply(panel.norm_name).fillna("")
    ch["pub"] = ch.published_at.dt.tz_localize(None)
    ch = ch[ch.pub < CUT].explode("groups")
    return ch.drop(columns=["cpv_codes", "ted_fields"])


# ---------------- signals with evidence ----------------
def pair_signals(t, pan, n, ch, inst):
    """One list of (kind, strength text, evidence notices [(id, date, kind, title, url, source)]) per tender."""
    e = n.explode("groups").rename(columns={"groups": "cpv4"})
    e["pair"] = e.buyer + "#" + e.cpv4
    want = set(t.buyer + "#" + t.cpv4)
    e = e[e.pair.isin(want)]
    by_pair = {k: g.sort_values("pub") for k, g in e.groupby("pair")}
    last_any = n.sort_values("pub").groupby("buyer").tail(1).set_index("buyer")
    first_any = n.sort_values("pub").groupby("buyer").head(1).set_index("buyer")
    chp = {k: g.sort_values("pub") for k, g in ch.assign(pair=ch.buyer + "#" + ch.groups).groupby("pair")}
    m12, m3 = CUT - pd.DateOffset(months=12), CUT - pd.DateOffset(months=3)

    def ted(r, why=""):
        return ("N|" + r.pubno, r.pub, r.kind, r.title if isinstance(r.title, str) else why, TED_URL.format(r.pubno), "TED")

    def chn(r):
        return ("N|" + r.notice_ref, r.pub, r.notice_type, r.title, r.url, r.source)

    out = []
    for r in t.itertuples():
        pair, sig = r.buyer + "#" + r.cpv4, []
        g = by_pair.get(pair)
        f = pan.loc[pair] if pair in pan.index else None
        if g is not None:
            # contract end: the notice whose lot end date is nearest ahead (within -3..+15 months)
            ends = g[g.kind.isin(["award", "call"])].explode("ends").dropna(subset=["ends"])
            ends = ends.assign(ends=pd.to_datetime(ends.ends, errors="coerce")).dropna(subset=["ends"])
            ends = ends[(ends.ends >= m3) & (ends.ends <= CUT + pd.DateOffset(months=15))]
            if len(ends):
                x = ends.sort_values("ends").iloc[0]
                sig.append(("contract_end", f"contract {'ended' if x.ends < CUT else 'ends'} {pd.Timestamp(x.ends):%Y-%m}", [ted(x)]))
            calls = g[g.kind == "call"]
            if len(calls):
                x = calls.iloc[-1]
                gap = f.A_median_gap if f is not None and pd.notna(f.A_median_gap) else None
                txt = f"last call {x.pub:%Y-%m}" + (f", buys about every {gap:.0f} months" if gap else "")
                sig.append(("buying_cycle", txt, [ted(c) for c in calls.tail(3).itertuples()][::-1]))
            pins = g[(g.kind == "pin") & (g.pub >= m12)]
            if len(pins):
                sig.append(("pin", f"{len(pins)} PIN or consultation in 12 months, last {pins.pub.iloc[-1]:%Y-%m}",
                            [ted(x) for x in pins.tail(3).itertuples()][::-1]))
            ch12 = g[(g.kind == "change") & (g.pub >= m12)]
            if len(ch12) >= 2:
                sig.append(("modifications", f"{len(ch12)} modifications or corrections in 12 months",
                            [ted(x) for x in ch12.tail(3).itertuples()][::-1]))
            dr = g[(g.kind == "direct") & (g.pub >= m12)]
            if len(dr):
                sig.append(("direct_award", "direct award (VEAT) in 12 months", [ted(dr.iloc[-1])]))
            if r.cpv4 == "3311":
                old = g[g.kind.isin(["award", "call"]) & (g.pub >= CUT - pd.DateOffset(years=10))
                        & (g.pub < CUT - pd.DateOffset(years=7))]
                if len(old):
                    sig.append(("imaging_cycle", f"imaging bought {old.pub.iloc[-1]:%Y} (7-10 years ago)", [ted(old.iloc[-1])]))
            eu = g[g.eu_funds & (g.pub >= CUT - pd.DateOffset(years=3))]
            if len(eu):
                sig.append(("eu_funds", "EU-funded notices in 3 years", [ted(eu.iloc[-1])]))
            aw = g[g.kind == "award"]
            if len(aw) and isinstance(r.incumbent_step3, str):
                sig.append(("last_award", f"last award {aw.pub.iloc[-1]:%Y-%m}", [ted(aw.iloc[-1])]))
        if f is not None and pd.notna(f.A_season_share_next6m) and f.A_season_share_next6m >= 0.5 and f.A_calls_all >= 3:
            sig.append(("season", f"{f.A_season_share_next6m:.0%} of its past calls fell in Dec-May", []))
        c = chp.get(pair)
        if c is not None:
            pin = c[(c.notice_type == "prior_info") & (~c.subtype.isin(["25", "26", "27", "28"])) & (c.pub >= m12)]  # 25-28: direct awards, not PINs
            if len(pin):
                sig.append(("pin_national", f"{len(pin)} PIN or consultation in the challenge data, last {pin.pub.iloc[-1]:%Y-%m}",
                            [chn(x) for x in pin.tail(3).itertuples()][::-1]))
            cn = c[(c.notice_type == "competition") & (c.pub >= m3)]
            if len(cn):
                sig.append(("recent_call_national", f"call published {cn.pub.iloc[-1]:%Y-%m} (may be this one)",
                            [chn(x) for x in cn.tail(2).itertuples()][::-1]))
        if isinstance(r.flag_central_framework, str):
            sig.append(("central_framework", f"central purchasing body active in this group: {r.flag_central_framework}", []))
        dt = str(r.deal_type)
        if "3 new buyer" in dt and not dt.startswith("3"):
            dt = "3 new buyer"                      # open renewal at a buyer that is also new: show both reasons
        if dt.startswith("2"):
            ev = [ted(last_any.loc[r.buyer])] if r.buyer in last_any.index else []
            sig.append(("new_category", str(r.why), ev))
        elif dt == "3 new buyer":
            ev = [ted(first_any.loc[r.buyer])] if r.buyer in first_any.index else []
            sig.append(("new_buyer", f"first medtech notice {first_any.loc[r.buyer].pub:%Y-%m}" if ev else "new buyer", ev))
        elif dt.startswith("3"):
            ev = []
            if r.buyer in inst.index:
                x = inst.loc[r.buyer]
                ev = [("N|" + x.pubno, x.pub, x.family, x.title, TED_URL.format(x.pubno), "TED")]
            sig.append(("pre_medtech", str(r.why), ev))
        out.append(sig)
    return out


def context_nodes(gr, t):
    """COCIR equipment age (imaging and radiotherapy groups) and RRF health projects, per country."""
    links = {}
    a = pd.read_parquet(common.DATA / "cocir_age_profile.parquet")
    a["country"] = a.country.replace({"GR": "EL"})
    a = a[a.modality.isin(["CT", "MRI"])].sort_values(["edition", "year"]).groupby(["country", "modality"]).tail(1)
    for x in a.itertuples():
        nid = gr.node(f"X|COCIR|{x.modality}|{x.country}", "Context", f"COCIR {x.modality} age, {x.country}",
                      source="COCIR", year=int(x.year), share_over_10y=float(x.share_10p),
                      text=f"{x.share_10p:.0%} of {x.modality} units over 10 years old ({x.year}, COCIR)")
        links.setdefault((x.country, "3311"), []).append(nid)
    rt = pd.read_parquet(common.DATA / "cocir_radiotherapy_age.parquet")
    rt["country"] = rt.country.replace({"GR": "EL"})
    for x in rt.sort_values("year").groupby("country").tail(1).itertuples():
        nid = gr.node(f"X|COCIR|LINAC|{x.country}", "Context", f"COCIR linac age, {x.country}", source="COCIR",
                      year=int(x.year), share_over_10y=float(x.share_10p),
                      text=f"{x.share_10p:.0%} of linacs over 10 years old ({x.year}, COCIR)")
        links.setdefault((x.country, "3315"), []).append(nid)
    rrf = pd.read_parquet(common.DATA / "rrf_health_projects.parquet")
    rrf = rrf[rrf.care].assign(cc=lambda d: d.country.map(COUNTRY_NAMES)).dropna(subset=["cc"])
    for cc, g in rrf.groupby("cc"):
        nid = gr.node(f"X|RRF|{cc}", "Context", f"RRF health care projects, {cc}", source="RRF showcase",
                      projects=len(g), url=g.url.iloc[0],
                      text=f"{len(g)} RRF health care projects on the Commission's showcase (RRF ended Aug 2026)")
        links.setdefault((cc, "*"), []).append(nid)
    return links, rrf


def rrf_buyer_links(gr, rrf, buyers):
    """Buyers named in an RRF health project page (exact normalised name inside the title or text)."""
    hits = 0
    rrf = rrf.assign(txt=(rrf.title.fillna("") + " " + rrf.summary.fillna("") + " " + rrf.description.fillna(""))
                     .map(lambda s: " " + (panel.norm_name(s) or "") + " "))
    for cc, g in rrf.groupby("cc"):
        bs = [b for b in buyers if b.startswith(cc + "|") and len(b) > 18]
        for x in g.itertuples():
            for b in bs:
                if " " + b.split("|", 1)[1] + " " in x.txt:
                    pid = gr.node("X|RRFP|" + x.url.rsplit("/", 1)[-1], "Context", x.title, source="RRF project",
                                  url=x.url, text=f"RRF project: {x.title}")
                    gr.edge("B|" + b, "FUNDED_BY", pid)
                    hits += 1
    return hits


# ---------------- build ----------------
def build_graph():
    OUT.mkdir(parents=True, exist_ok=True)
    R = common.RESULTS
    t, pan = load_tenders()
    log(f"predicted tenders: {len(t):,} ({t.deal_type.value_counts().to_dict()})")
    n = notice_frame()
    ch = challenge_notices()
    inst = institution_notices()
    sigs = pair_signals(t, pan, n, ch, inst)
    log("signals built")
    gr = G()
    # CPV and regions
    gr.node("CPV|33", "CPV", "33 medical equipment, pharmaceuticals and personal care", level=2)
    for g in sorted(set(t.cpv4) - {"33"}):
        name = t[t.cpv4 == g].cpv_group.iloc[0]
        gr.node(f"CPV|{g}", "CPV", name, level=4)
        gr.edge(f"CPV|{g}", "SUBCLASS_OF", "CPV|33")
    ctx, rrf = context_nodes(gr, t)
    # buyers and tenders
    for r, sig in zip(t.itertuples(), sigs):
        b = gr.node("B|" + r.buyer, "Buyer", r.buyer_name, country=r.country,
                    nuts2=r.nuts2 if isinstance(r.nuts2, str) else None)
        gr.node("R|" + r.country, "Region", r.country, level="country")
        if isinstance(r.nuts2, str):
            gr.node("R|" + r.nuts2, "Region", r.nuts2, level="NUTS2")
            gr.edge("R|" + r.nuts2, "LOCATED_IN", "R|" + r.country)
            gr.edge(b, "LOCATED_IN", "R|" + r.nuts2)
        else:
            gr.edge(b, "LOCATED_IN", "R|" + r.country)
        tid = gr.node(r.tender_id, "PredictedTender", f"{r.buyer_name}: {r.cpv_group}", deal_type=r.deal_type,
                      stage=r.stage, expected_window=r.expected_window if isinstance(r.expected_window, str) else None,
                      p_call_6m=None if pd.isna(r.p_call_6m) else float(r.p_call_6m),
                      p_call_12m=float(r.p_call_12m), single_bid_rate=None if pd.isna(r.single_bid_rate) else float(r.single_bid_rate))
        gr.edge(b, "ISSUES", tid, deal_type=r.deal_type)
        gr.edge(tid, "IN_CPV", "CPV|" + r.cpv4)
        for kind, txt, ev in sig:
            sid = gr.node(f"S|{r.tender_id}|{kind}", "Signal", txt, kind=kind)
            gr.edge(tid, "TRIGGERED_BY", sid)
            for nid, date, nk, title, url, src in ev:
                gr.node(nid, "Notice", title if isinstance(title, str) else nid[2:], date=str(pd.Timestamp(date).date()),
                        notice_kind=nk, url=url, source=src)
                gr.edge(sid, "EVIDENCED_BY", nid)
        for x in ctx.get((r.country, r.cpv4), []) + ctx.get((r.country, "*"), []):
            gr.edge(tid, "HAS_CONTEXT", x)
    rrf_hits = rrf_buyer_links(gr, rrf, set(t.buyer))
    log(f"RRF project pages naming a graph buyer: {rrf_hits}")
    # companies: step 3 likely winners, step 4 relevance, incumbents
    tk = t.set_index(["country", "buyer_name", "cpv_group"]).tender_id
    tk = tk[~tk.index.duplicated()]
    ls = pd.read_csv(R / "step3" / "step3_likely_suppliers_2027.csv")
    m = pd.read_csv(R / "step4" / "step4_matches_2027.csv")
    eud = set(pd.read_parquet(common.DATA / "eudamed_actors.parquet", columns=["name", "status"])
              .query("status == 'Active'").name.map(inc.norm_supplier).dropna())

    def comp(name):
        k = inc.norm_supplier(name)
        if not k:
            return None
        return gr.node("C|" + k, "Company", display(name), eudamed_registered=k in eud)

    for x in ls.itertuples():
        tid = tk.get((x.country, x.buyer_name, x.cpv_group))
        c = comp(x.supplier_name) if tid else None
        if c:
            gr.edge(c, "LIKELY_WINS", tid, p_win=float(x.p_win), rank=int(x.rank),
                    wins_in_pair=float(x.wins_in_pair), wins_at_buyer=float(x.wins_at_buyer))
    for x in m.itertuples():
        tid = tk.get((x.country, x.buyer_name, x.cpv_group))
        c = comp(x.supplier_name) if tid else None
        if c:
            gr.edge(c, "RELEVANT_TO", tid, relevance=float(x.relevance), rank=int(x.rank),
                    reason=x.reason if isinstance(x.reason, str) else None)
    sf = pd.read_csv(R / "step4" / "step4_supplier_feed_2027.csv")
    for x in sf.itertuples():           # each supplier's top 25 (beyond the top 10 per tender above)
        tid = tk.get((x.country, x.buyer_name, x.cpv_group))
        c = comp(x.supplier_name) if tid else None
        if c:
            gr.edge(c, "RELEVANT_TO", tid, relevance=float(x.relevance), rank=None,
                    reason=x.reason if isinstance(x.reason, str) else None)
    for r in t[t.incumbent_step3.notna()].itertuples():
        c = comp(r.incumbent_step3)
        if c:
            gr.edge(c, "INCUMBENT_OF", r.tender_id, p_keep=None if pd.isna(r.p_incumbent_keeps_step3)
                    else float(r.p_incumbent_keeps_step3))
    # purchase history between graph buyers and graph companies
    comps = {i[2:] for i in gr.seen if i.startswith("C|")}
    buyers = set(t.buyer)
    e = inc.edges(pd.read_parquet(common.DATA / "ted_buyer_notices.parquet"))
    e = e[(e.date < CUT) & e.buyer.isin(buyers) & e.supplier.isin(comps)]
    h = e.groupby(["buyer", "supplier"]).agg(wins=("date", "size"), last_win=("date", "max"),
                                             groups=("cpv4", lambda s: ",".join(sorted(set(s))))).reset_index()
    for x in h.itertuples():
        gr.edge("B|" + x.buyer, "BOUGHT_FROM", "C|" + x.supplier, wins=int(x.wins), last_win=str(x.last_win.date()),
                groups=x.groups)
    nodes, edges = gr.frames()
    log(f"graph: {len(nodes):,} nodes, {len(edges):,} edges")
    write_graph(nodes, edges)
    tenders = tender_table(t, sigs, edges, nodes)
    feed_c = company_feed(tenders, edges, nodes, R)
    summary(nodes, edges, tenders, feed_c, rrf_hits)


def write_graph(nodes, edges):
    core = {"id", "label", "name"}
    attrs = lambda df, keep: df.drop(columns=list(keep)).apply(
        lambda r: json.dumps({k: v for k, v in r.items() if v is not None and not (isinstance(v, float) and np.isnan(v))},
                             ensure_ascii=False, default=str), axis=1)
    nn = nodes[["id", "label", "name"]].assign(attrs=attrs(nodes, core))
    ee = edges[["src", "type", "dst"]].assign(attrs=attrs(edges, {"src", "type", "dst"}))
    nn.to_parquet(OUT / "graph_nodes.parquet", index=False)
    ee.to_parquet(OUT / "graph_edges.parquet", index=False)
    neo = OUT / "neo4j"
    neo.mkdir(exist_ok=True)
    for lab, g in nodes.groupby("label"):
        g = g.dropna(axis=1, how="all").rename(columns={"id": "id:ID"})
        g[":LABEL"] = lab
        g.to_csv(neo / f"nodes_{lab}.csv", index=False)
    for typ, g in edges.groupby("type"):
        g = g.dropna(axis=1, how="all").rename(columns={"src": ":START_ID", "dst": ":END_ID", "type": ":TYPE"})
        g.to_csv(neo / f"rels_{typ}.csv", index=False)
    (neo / "IMPORT.txt").write_text(
        "neo4j-admin database import full tenderkg \\\n" +
        " \\\n".join(f"  --nodes={p.name}" for p in sorted(neo.glob("nodes_*.csv"))) + " \\\n" +
        " \\\n".join(f"  --relationships={p.name}" for p in sorted(neo.glob("rels_*.csv"))) + "\n")


SIG_SEP = " | "


def tender_table(t, sigs, edges, nodes):
    url = nodes.set_index("id").get("url")
    ev = edges[edges.type == "EVIDENCED_BY"]
    ev = ev.assign(tender=ev.src.str[2:].str.rsplit("|", n=1).str[0], url=ev.dst.map(url))  # S|<tender>|<kind>
    ev_urls = ev.groupby("tender").url.agg(lambda s: " ".join(list(dict.fromkeys(s.dropna()))[:4]))
    rel = edges[edges.type == "RELEVANT_TO"].sort_values("relevance", ascending=False)
    names = nodes.set_index("id").name
    comp = rel.groupby("dst").apply(lambda g: "; ".join(f"{names[s]} ({v:.2f})" for s, v in zip(g.src[:5], g.relevance[:5])))
    lw = edges[edges.type == "LIKELY_WINS"].sort_values("p_win", ascending=False)
    comp3 = lw.groupby("dst").apply(lambda g: "; ".join(f"{names[s]} ({v:.2f})" for s, v in zip(g.src[:5], g.p_win[:5])))
    ctx = edges[edges.type == "HAS_CONTEXT"].assign(text=lambda d: d.dst.map(nodes.set_index("id").get("text")))
    ctxt = ctx.groupby("src").text.agg(lambda s: "; ".join(s.dropna()))
    t = t.assign(incumbent_step3=t.incumbent_step3.map(display))
    out = t[["tender_id", "deal_type", "stage", "buyer", "buyer_name", "country", "nuts2", "cpv_group", "expected_window",
             "p_call_6m", "p_call_12m", "deal_score", "opportunity_score", "incumbent_step3", "p_incumbent_keeps_step3",
             "p_new_supplier_wins", "single_bid_rate", "early_warning"]].copy()
    # " | ", not "; ": some texts contain "; " (central purchasing body lists, new-category reasons), and the
    # column must split back into one text per kind in signal_kinds
    assert not any(" | " in s[1] for sg in sigs for s in sg), "a signal text contains the separator"
    out["signals"] = [SIG_SEP.join(s[1] for s in sg) for sg in sigs]
    out["signal_kinds"] = [",".join(s[0] for s in sg) for sg in sigs]
    out["n_signals"] = [len(sg) for sg in sigs]
    out["evidence_urls"] = out.tender_id.map(ev_urls)
    out["likely_bidders_step4"] = out.tender_id.map(comp)
    out["likely_winners_step3"] = out.tender_id.map(comp3)
    out["context"] = out.tender_id.map(ctxt)
    out["rank_score"] = out.deal_score.fillna(out.opportunity_score).fillna(out.p_call_12m)
    out = out.sort_values("rank_score", ascending=False)
    out.to_csv(OUT / "step5_tenders_2027.csv", index=False)
    return out


def company_feed(tenders, edges, nodes, R):
    """Per company: its opportunities (step 4's supplier feed, where it is not the incumbent) and its own renewals."""
    f = pd.read_csv(R / "step4" / "step4_supplier_feed_2027.csv")
    tk = tenders.set_index(["country", "buyer_name", "cpv_group"]).tender_id
    tk = tk[~tk.index.duplicated()]
    f["tender_id"] = [tk.get(k) for k in zip(f.country, f.buyer_name, f.cpv_group)]
    f = f.dropna(subset=["tender_id"]).assign(role="opportunity")
    inc_rows = tenders[tenders.incumbent_step3.notna()][["tender_id", "incumbent_step3", "country", "buyer_name",
                                                          "cpv_group", "deal_type", "p_call_12m"]]
    inc_rows = inc_rows.rename(columns={"incumbent_step3": "supplier_name"}).assign(role="own renewal (incumbent)")
    f = pd.concat([f, inc_rows], ignore_index=True)
    names = nodes.set_index("id").name
    rel = edges[edges.type == "RELEVANT_TO"][["src", "dst", "relevance"]]
    lw = edges[edges.type == "LIKELY_WINS"][["src", "dst", "p_win"]].rename(columns={"p_win": "relevance"})
    cand = pd.concat([rel, lw[~lw.set_index(["src", "dst"]).index.isin(rel.set_index(["src", "dst"]).index)]
                      .assign(relevance=lambda d: d.relevance * 0)])   # step-3 names fill in where step 4 has none
    cand = cand.sort_values("relevance", ascending=False).groupby("dst")
    top = {k: list(zip(g.src, g.relevance))[:8] for k, g in cand}
    f["company_id"] = "C|" + f.supplier_name.map(inc.norm_supplier).fillna("")

    def competitors(r):
        xs = [(names[s], v) for s, v in top.get(r.tender_id, []) if s != r.company_id][:3]
        return "; ".join(f"{n} ({v:.2f})" if v > 0 else n for n, v in xs)

    f["competitors"] = f.apply(competitors, axis=1)
    tt = tenders.set_index("tender_id")
    for c in ["expected_window", "evidence_urls", "incumbent_step3", "p_incumbent_keeps_step3", "single_bid_rate"]:
        f[c] = f.tender_id.map(tt[c])
    f["p_call_12m"] = f.tender_id.map(tt.p_call_12m).fillna(f.p_call_12m)
    # the tender's deal type, so a "1 open renewal + 3 new buyer" tender (listed once per deal type by step 4)
    # becomes one row per company
    f["deal_type"] = f.tender_id.map(tt.deal_type).fillna(f.deal_type)
    # expected wins only where there is a fit (opportunities); own renewals have no relevance, so none
    f["expected_value"] = f.p_call_12m * f.relevance
    f = (f.sort_values("relevance", ascending=False, na_position="last")
         .drop_duplicates(["supplier_name", "tender_id", "role"]))
    # signals, evidence URLs and context are per tender: join step5_tenders_2027.csv on tender_id (keeps this file
    # under GitHub's 100 MB limit)
    cols = ["supplier_name", "role", "tender_id", "buyer_name", "country", "cpv_group", "deal_type", "expected_window",
            "p_call_12m", "relevance", "expected_value", "incumbent_step3", "p_incumbent_keeps_step3", "competitors",
            "single_bid_rate", "reason", "supplies_buyer"]
    f = f[cols].rename(columns={"incumbent_step3": "incumbent", "p_incumbent_keeps_step3": "p_incumbent_keeps"})
    f["supplier_name"], f["incumbent"] = f.supplier_name.map(display), f.incumbent.map(display)
    f = f.drop_duplicates(["supplier_name", "tender_id", "role"])   # raw names that display the same
    f = (f.assign(_k=f.expected_value.fillna(f.p_call_12m))
         .sort_values(["supplier_name", "role", "_k"], ascending=[True, True, False]).drop(columns="_k"))
    f.to_csv(OUT / "step5_company_feed_2027.csv", index=False)
    return f


def summary(nodes, edges, tenders, fc, rrf_hits):
    s = {"cutoff": str(CUT.date()),
         "nodes": nodes.label.value_counts().to_dict(), "edges": edges.type.value_counts().to_dict(),
         "tenders": int(len(tenders)), "tenders_by_deal_type": tenders.deal_type.value_counts().to_dict(),
         "traceability": {
             "tenders_with_a_signal": float((tenders.n_signals > 0).mean()),
             "tenders_with_an_evidence_url": float(tenders.evidence_urls.notna().mean()),
             "actionable_tenders_with_an_evidence_url": float(tenders[~tenders.deal_type.str.startswith("watch")
                                                                      & ~tenders.deal_type.str.startswith("incumbent")]
                                                               .evidence_urls.notna().mean()),
             "signal_kinds": pd.Series(",".join(tenders.signal_kinds).split(",")).replace("", np.nan).dropna()
                             .value_counts().to_dict(),
             "median_signals_per_tender": float(tenders.n_signals.median())},
         "company_feed": {"rows": int(len(fc)), "companies": int(fc.supplier_name.nunique()),
                          "rows_by_role": fc.role.value_counts().to_dict(),
                          "rows_with_competitors": float((fc.competitors.str.len() > 0).mean()),
                          "rows_with_evidence_url": float(fc.tender_id.map(tenders.set_index("tender_id").evidence_urls)
                                                          .notna().mean())},
         "rrf_project_pages_naming_a_buyer": int(rrf_hits),
         "note": ("TenderKG gives no benchmark protocol or numbers, so step 5 adds no model; its accuracy is that of "
                  "steps 2-4 (see their summaries). These checks cover traceability: every tender's reasons and the "
                  "notices behind them.")}
    (OUT / "step5_summary.json").write_text(json.dumps(s, indent=2, default=str))
    log(json.dumps(s["traceability"], indent=1, default=str))
    log(json.dumps(s["company_feed"], indent=1, default=str))
