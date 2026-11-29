"""Whiteboard step 6: predict the call. Draft what each predicted tender will most likely ask for.

The board: "Input: buyer's past calls and documents, PIN and consultation text, similar calls in the graph,
regulatory context (MDR / IVDR). Method: retrieve the closest past calls, extract their requirements, and have an
LLM draft the expected call with a source for each line. Output: a call brief: lots, technical requirements,
award criteria weights, selection criteria, value range, timeline." No study was named for this step.

Built here as retrieval plus extraction, with every line traced to the notices it came from:
  1. Call content. pull_ted_calls keeps the content of every eForms medtech call and PIN since Nov 2023: lots
     (titles, CPV, estimated value), award criteria (type, name, weight), selection criteria, tender deadline,
     procedure, framework, duration, renewals, SME suitability, green criteria. A procedure is one call, grouped
     by TED's procedure identifier (re-versions merged exactly), dated by its first publication.
  2. Retrieval, nearest first. For a tender (buyer b, CPV group g) each field comes from the first level that
     has enough calls with that field:
       buyer   b's own calls in g (at least MIN_OWN, chosen on the validation block)
       peers   "similar calls in the graph": calls in g by the 5 buyers in b's country whose suppliers in g overlap
               most with b's (Jaccard over the step-5 BOUGHT_FROM history, as of the snapshot)
       country calls in g in b's country
       europe  calls in g anywhere
     A PIN or market consultation by b in g in the 12 months before overrides history for what it states
     (title, lots, value).
  3. Extraction. Categorical fields take the most common value of the last calls at that level (procedure type,
     framework, price-only award, SME lots); numbers the median (lots, duration, deadline, price weight); the
     value range the spread of the last values; sets the most frequent members (8-digit CPVs, quality criteria
     names, selection criteria types). Lot titles come from the closest call.
  4. Documents (challenge documents.parquet, from about June 2026): MDR / IVDR citations, warranty months,
     trade-in, training and installation, per buyer and group where the buyer is in the sample, and as shares of
     each group's calls otherwise.
  5. Drafting. The brief is written from a template, each line followed by its sources. This stands in for the
     board's LLM, as step 4's features stand in for its agents: the structured brief (step6_briefs_2027.jsonl)
     is the input an LLM would rewrite, and nothing in it is generated without a source.

Backtest (the board asks for a check like step 4's): each test call is "predicted" from what was published at
least LAG (6 months, the middle of the feed's 0-12 month window) before it, and compared field by field with
what the call actually asked. Baseline: the country x group level alone (the obvious prior). Splits follow
common.SPLIT_SCHEME: asis validates on calls from Mar to Aug 2025 and tests from Sep 2025 (as step 3); 70_15_15
uses chrono_blocks with a LAG purge.

Outputs (results/step6/): step6_briefs_2027.csv and .jsonl (one brief per predicted tender with a group),
step6_backtest.csv (field x method x subset), step6_summary.json; CallBrief and Amount nodes are added to the
step-5 graph and a short brief to the company feed. No contact details are kept (e-mails and phone numbers are
removed from quoted text)."""
import bisect, gzip, json, re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from . import common, panel
from . import graph as kg
from . import incumbents as inc

OUT = common.RESULTS / "step6"
CUT = kg.CUT
LAG = pd.DateOffset(months=6)
PIN_WINDOW = pd.DateOffset(months=12)
K_NEAR, K_FAR = 5, 30            # calls used at the buyer / peers levels, and at the country / europe levels
N_PEERS = 5
RAW = common.ROOT / "data_raw" / "ted_calls"
TED_URL = kg.TED_URL
# approximate 2025 EUR rates, only to compare values across currencies (guess: good to about 5%)
FX = {"EUR": 1, "PLN": 0.234, "SEK": 0.088, "NOK": 0.085, "DKK": 0.134, "CZK": 0.040, "HUF": 0.0025, "RON": 0.20,
      "BGN": 0.511, "CHF": 1.07, "ISK": 0.0068, "GBP": 1.18, "MKD": 0.0163, "RSD": 0.0085, "USD": 0.92, "ALL": 0.0102}
PROC = {"open": "open", "restricted": "restricted", "neg-w-call": "negotiated with call", "comp-dial": "competitive dialogue",
        "innovation": "innovation partnership", "neg-wo-call": "negotiated without call", "oth-single": "other (single stage)",
        "oth-mult": "other (multi stage)"}
SEL_DETAIL = {"suit-reg-trade": "entry in a trade register", "suit-reg-prof": "entry in a professional register",
              "suit-auth-mbrshp": "authorisation or membership", "stand-to-gen": "general yearly turnover",
              "stand-to-avg": "average yearly turnover", "stand-to-spec": "turnover in the field",
              "stand-to-spec-avg": "average turnover in the field", "stand-ins": "professional risk insurance",
              "stand-ratio": "financial ratio", "stand-other": "other economic or financial requirement",
              "abil-ref-supply": "references of similar supplies", "abil-ref-services": "references of similar services",
              "abil-ref-work": "references of similar works", "abil-qual-inst": "certificates by quality-control institutes",
              "abil-qual-smp-w-autent": "samples, descriptions or photographs with authentication",
              "abil-qual-smp-wo-autent": "samples, descriptions or photographs", "abil-staff-qual": "staff qualifications",
              "abil-staff-tech-work": "technicians for the work", "abil-staff-tech-ctrl": "technicians for quality control",
              "abil-staff-yrly-avg-mp": "average yearly staff", "abil-staff-yrly-no-mgmt": "yearly managerial staff",
              "abil-subc": "share subcontracted", "abil-mgmt-qual": "quality management measures",
              "abil-mgmt-env": "environmental management measures", "abil-mgmt-supply": "supply chain management",
              "abil-facil-tools": "tools, plant or equipment", "abil-facil-res": "study and research facilities",
              "sche-qu-cert-indep": "independent quality certificate (e.g. ISO 9001, ISO 13485)",
              "sche-env-cert-indep": "independent environmental certificate", "sec-supply": "security of supply",
              "sec-inf": "information security", "sec-proc": "security of processing"}


def sel_class(code):
    """eForms selection criteria, old (sui-act, ef-stand, tp-abil) and new detailed (slc-...) codes, as 4 classes."""
    c = code.replace("slc-", "")
    return ("sui-act" if c.startswith(("sui", "suit")) else "ef-stand" if c.startswith(("ef-", "stand")) else
            "tp-abil" if c.startswith(("tp-", "abil", "sche")) else "other")


SEL = {"sui-act": "suitability (registration)", "ef-stand": "economic and financial standing (e.g. turnover)",
       "tp-abil": "technical and professional ability (e.g. references)", "other": "other"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"\+?\d[\d ()/-]{7,}\d")
CAT = ["proc_type", "framework", "price_only", "sme"]
NUM = ["n_lots", "duration_m", "deadline_d", "price_weight"]
FIELDS = CAT + NUM + ["value", "cpvs", "sel_types", "quality_names", "text"]


def log(*a):
    inc.log(*a)


def redact(s):
    return PHONE.sub("[phone]", EMAIL.sub("[e-mail]", s)) if isinstance(s, str) else s


# ---------------- 1. call content ----------------
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_notice(x):
    t = x.get("notice-type") or ""
    kind = "call" if t.startswith("cn-") else "pin" if t.startswith("pin") else None
    groups = panel.cpv_groups(x.get("classification-cpv"))
    name = panel.first(x.get("buyer-name"))
    country = panel.ISO3.get(panel.first(x.get("buyer-country")))
    b = panel.norm_name(name)
    if not kind or not groups or not b or not country or country == "GB":
        return None
    pub = pd.to_datetime((x.get("publication-date") or "")[:10], errors="coerce")
    types = [str(s) for s in x.get("award-criterion-type-lot") or []]
    nums = [_num(v) for v in x.get("award-criterion-number-lot") or []]
    names = [n for n in x.get("award-criterion-name-lot") or [] if isinstance(n, str)]
    price_only = (all(s in ("price", "cost") for s in types)) if types else None
    pw = np.nan
    if types and len(types) == len(nums) and np.nansum(nums) > 0:
        pw = 100 * np.nansum([n for s, n in zip(types, nums) if s in ("price", "cost")]) / np.nansum(nums)
    elif price_only:
        pw = 100.0
    qnames = []
    if len(names) == len(types):
        qnames = sorted({n.strip()[:60] for n, s in zip(names, types) if s == "quality"})
    units = x.get("duration-period-unit-lot") or []
    dur = [_num(v) * {"DAY": 1 / 30.44, "WEEK": 7 / 30.44, "MONTH": 1, "YEAR": 12}.get(
        str(units[i] if i < len(units) else (units[0] if units else "MONTH")).upper(), 1)
        for i, v in enumerate(x.get("duration-period-value-lot") or [])]
    dur = [d for d in dur if 0 < d < 144]
    dl = [pd.to_datetime(str(d)[:10], errors="coerce") for d in x.get("deadline-receipt-tender-date-lot") or []]
    dl = [(d - pub).days for d in dl if pd.notna(d)]
    dl = [d for d in dl if 5 <= d <= 365]
    cur = panel.first(x.get("estimated-value-cur-proc")) or panel.first(x.get("estimated-value-cur-lot")) or "EUR"
    v = _num(x.get("estimated-value-proc"))
    if not np.isfinite(v) or v <= 0:
        lv = [_num(s) for s in x.get("estimated-value-lot") or []]
        v = np.nansum(lv) if lv and np.nansum(lv) > 0 else np.nan
    v = v * FX[cur] if cur in FX and np.isfinite(v) else np.nan
    v = v if 1e3 <= v <= 5e9 else np.nan
    cpvs = [c[:8] for c in (x.get("main-classification-lot") or []) + (x.get("classification-cpv") or [])
            if isinstance(c, str) and c.startswith("33")]
    lots = x.get("identifier-lot") or []
    titles = list(dict.fromkeys(s.strip() for s in x.get("title-lot") or [] if isinstance(s, str) and s.strip()))
    sraw = [s for s in x.get("selection-criterion-lot") or [] if isinstance(s, str)]
    sel = sorted({sel_class(s) for s in sraw})
    sel_detail = sorted({SEL_DETAIL[s[4:]] for s in sraw if s.startswith("slc-") and s[4:] in SEL_DETAIL})
    seld = [s for s in x.get("selection-criterion-description-lot") or [] if isinstance(s, str) and re.search(r"\d", s)]
    sme = x.get("sme-lot")
    green = x.get("green-procurement-criteria-lot")
    fw = x.get("framework-agreement-lot")
    ren = [int(r) for r in x.get("renewal-maximum-lot") or [] if str(r).isdigit()]
    return dict(
        pubno=x.get("publication-number"), pub=pub, kind=kind, notice_type=t, subtype=x.get("notice-subtype"),
        proc_id=x.get("procedure-identifier") or x.get("publication-number"), version=_num(x.get("notice-version")),
        country=country, buyer=f"{country}|{b}", buyer_name=name, groups=groups,
        title=panel.first(x.get("title-proc")), desc=panel.first(x.get("description-proc")),
        proc_type=x.get("procedure-type") if isinstance(x.get("procedure-type"), str) else panel.first(x.get("procedure-type")),
        framework=(any(f not in (None, "none") for f in fw) if fw else None),
        renewals=max(ren) if ren else np.nan, duration_m=np.median(dur) if dur else np.nan,
        deadline_d=np.median(dl) if dl else np.nan, value=v, n_lots=max(len(set(lots)), 1) if lots else np.nan,
        lot_titles=titles[:15], cpvs=[c for c, _ in Counter(cpvs).most_common(6)],
        price_only=price_only, price_weight=pw, quality_names=qnames, sel_types=sel, sel_detail=sel_detail,
        sel_desc=redact(seld[0][:500]) if seld else None,
        sme=(any(bool(s) for s in sme) if sme else None),
        green=(any(g not in (None, "none") for g in green) if green else None),
        options=redact(panel.first(x.get("option-description-lot"))))


def load_calls():
    """One row per procedure (calls) and per PIN, from the pull. Cached in data/ted_calls.parquet."""
    cache = common.DATA / "ted_calls.parquet"
    files = sorted(RAW.glob("ted_calls_*.jsonl")) + sorted(RAW.glob("ted_calls_*.jsonl.gz"))   # gzipped in git
    if cache.exists() and (not files or cache.stat().st_mtime > max(f.stat().st_mtime for f in files)):
        return pd.read_parquet(cache)
    rows = []
    for f in files:
        with (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)) as fh:
            for line in fh:
                r = parse_notice(json.loads(line))
                if r:
                    rows.append(r)
    d = pd.DataFrame(rows).dropna(subset=["pub"]).drop_duplicates("pubno")
    calls = d[d.kind == "call"].sort_values(["proc_id", "version", "pub"])
    first_pub = calls.groupby("proc_id").pub.min()
    calls = calls.groupby("proc_id").tail(1).assign(pub=lambda x: x.proc_id.map(first_pub))   # latest version, first date
    pins = d[(d.kind == "pin") & ~d.subtype.astype(str).isin(["25", "26", "27", "28"])].sort_values(["proc_id", "version"])
    pins = pins.groupby("proc_id").tail(1)
    out = pd.concat([calls, pins], ignore_index=True)
    out["text"] = (out.title.fillna("") + " " + out.lot_titles.apply(lambda t: " ".join(t))).str.strip()
    out.to_parquet(cache, index=False)
    log(f"calls: {len(calls):,} procedures ({len(d[d.kind == 'call']):,} notices); PINs: {len(pins):,}")
    return out


# ---------------- 2. retrieval ----------------
class Index:
    """Calls by pair, by country x group and by group, sorted by date, for 'last k before t' lookups."""

    def __init__(self, calls):
        e = calls.explode("groups").rename(columns={"groups": "g"}).sort_values("pub").reset_index(drop=True)
        self.e = e
        self.t = e.pub.values
        self.by = {}
        for name, keys in (("pair", e.buyer + "#" + e.g), ("country", e.country + "#" + e.g), ("europe", e.g)):
            self.by[name] = {k: (g.pub.values, g.index.values) for k, g in e.groupby(keys)}

    def last(self, level, key, before, k):
        x = self.by[level].get(key)
        if x is None:
            return np.array([], dtype=int)
        i = np.searchsorted(x[0], np.datetime64(before), side="left")
        return x[1][max(0, i - k):i][::-1]          # most recent first

    def peers(self, buyers, g, before, k):
        idx = [self.last("pair", f"{b}#{g}", before, k) for b in buyers]
        idx = np.concatenate(idx) if idx else np.array([], dtype=int)
        return idx[np.argsort(-self.t[idx].astype("int64"))][:k] if len(idx) else idx


class Peers:
    """The buyers whose suppliers in a group overlap most with b's, in b's country (the graph's BOUGHT_FROM)."""

    def __init__(self, edges, snapshot):
        e = edges[edges.date < snapshot]
        self.sets = e.groupby(["buyer", "cpv4"]).supplier.agg(frozenset).to_dict()
        inv = {}
        for (b, g), s in self.sets.items():
            c = b.split("|", 1)[0]
            for sup in s:
                inv.setdefault((c, g, sup), set()).add(b)
        self.inv = inv
        self.cache = {}

    def of(self, b, g):
        key = (b, g)
        if key in self.cache:
            return self.cache[key]
        s = self.sets.get(key)
        out = []
        if s:
            c = b.split("|", 1)[0]
            cand = Counter()
            for sup in s:
                for o in self.inv.get((c, g, sup), ()):
                    if o != b:
                        cand[o] += 1
            sc = {o: n / len(s | self.sets[(o, g)]) for o, n in cand.items()}
            out = [o for o, _ in sorted(sc.items(), key=lambda z: -z[1])[:N_PEERS]]
        self.cache[key] = out
        return out


def levels(ix, peers, b, g, before, start="buyer"):
    c = b.split("|", 1)[0]
    lv = [("buyer", ix.last("pair", f"{b}#{g}", before, K_NEAR)),
          ("peers", ix.peers(peers.of(b, g), g, before, K_NEAR) if peers else np.array([], dtype=int)),
          ("country", ix.last("country", f"{c}#{g}", before, K_FAR)),
          ("europe", ix.last("europe", g, before, K_FAR))]
    if start == "country":
        lv = lv[2:]
    return lv


def pick(ix, lv, field, min_own):
    """The first level with enough calls that carry `field`; returns (level, rows)."""
    e = ix.e
    for name, idx in lv:
        if not len(idx):
            continue
        col = e[field].values[idx]
        ok = idx[[_has(v) for v in col]]
        need = min_own if name in ("buyer", "peers") else 3
        if len(ok) >= need:
            return name, ok
    return None, np.array([], dtype=int)


def _has(v):
    if v is None:
        return False
    if isinstance(v, (list, np.ndarray)):
        return len(v) > 0
    if isinstance(v, float):
        return np.isfinite(v)
    if isinstance(v, str):
        return bool(v.strip())
    return True


def predict(ix, lv, min_own):
    """Predicted value, level and source rows for each field."""
    e, out = ix.e, {}
    for f in CAT:
        lvl, rows = pick(ix, lv, f, min_own)
        if lvl:
            vals = list(e[f].values[rows])
            out[f] = (Counter(vals).most_common(1)[0][0], lvl, rows)
    for f in NUM:
        lvl, rows = pick(ix, lv, f, min_own)
        if lvl:
            out[f] = (float(np.median(e[f].values[rows].astype(float))), lvl, rows)
    lvl, rows = pick(ix, lv, "value", min_own)
    if lvl:
        v = e.value.values[rows].astype(float)
        lo, hi = (np.percentile(v, 25), np.percentile(v, 75)) if lvl in ("country", "europe") else (v.min(), v.max())
        out["value"] = ((float(np.median(v)), float(lo), float(hi)), lvl, rows)
    for f, n in (("cpvs", 3), ("quality_names", 3)):
        lvl, rows = pick(ix, lv, f, min_own)
        if lvl:
            first = {}
            cnt = Counter()
            for r in rows:
                for x in e[f].values[r]:
                    k = x.strip().lower().rstrip(".")
                    first.setdefault(k, x.strip().rstrip("."))
                    cnt[k] += 1
            out[f] = ([first[k] for k, _ in cnt.most_common(n)], lvl, rows)
    lvl, rows = pick(ix, lv, "sel_types", min_own)
    if lvl:   # the most common SET of selection criteria types (the top members over-predict: Jaccard falls)
        sets = Counter(tuple(sorted(e.sel_types.values[r])) for r in rows)
        out["sel_types"] = (list(sets.most_common(1)[0][0]), lvl, rows)
    lvl, rows = pick(ix, lv, "text", min_own)
    if lvl:
        out["text"] = (" ".join(e.text.values[rows[:3]]), lvl, rows)
        out["lot_titles"] = (list(e.lot_titles.values[rows[0]])[:10], lvl, rows[:1])
    return out


# ---------------- 3. backtest ----------------
def lots_bucket(n):
    return None if not np.isfinite(n) else 0 if n <= 1 else 1 if n <= 5 else 2 if n <= 20 else 3


def score_one(p, a, tf):
    """Per-field scores of a prediction p against the actual call a (a row of Index.e)."""
    s = {}
    for f in ["proc_type", "framework", "price_only", "sme"]:
        if f in p and _has(a[f]):
            s[f] = float(p[f][0] == a[f])
    if "n_lots" in p and _has(a.n_lots):
        s["n_lots"] = float(lots_bucket(p["n_lots"][0]) == lots_bucket(a.n_lots))
    if "duration_m" in p and _has(a.duration_m):
        s["duration_m"] = float(abs(p["duration_m"][0] - a.duration_m) <= max(3, 0.25 * a.duration_m))
    if "deadline_d" in p and _has(a.deadline_d):
        s["deadline_d"] = float(abs(p["deadline_d"][0] - a.deadline_d) <= 7)
    if "price_weight" in p and _has(a.price_weight):
        s["price_weight"] = float(abs(p["price_weight"][0] - a.price_weight) <= 10)
    if "value" in p and _has(a.value):
        med, lo, hi = p["value"][0]
        s["value"] = float(abs(np.log10(med) - np.log10(a.value)) <= np.log10(2))     # within a factor of 2
        s["value_in_range"] = float(lo <= a.value <= hi)
    if "cpvs" in p and _has(a.cpvs):
        s["cpvs"] = float(bool(set(p["cpvs"][0]) & set(a.cpvs)))
    if "sel_types" in p and _has(a.sel_types):
        x, y = set(p["sel_types"][0]), set(a.sel_types)
        s["sel_types"] = len(x & y) / len(x | y)
    if "quality_names" in p and _has(a.quality_names):
        s["quality_names"] = float(bool({q.lower() for q in p["quality_names"][0]} & {q.lower() for q in a.quality_names}))
    if "text" in p and _has(a.text):
        v = tf.transform([p["text"][0], a.text])
        s["text"] = float((v[0] @ v[1].T).toarray()[0, 0])
    return s


def backtest(ix, edges, calls_pins, tf):
    """Score briefs for the calls of the validation and test blocks of the scheme."""
    e = ix.e
    if common.SCHEME == "asis":
        va = (e.pub >= "2025-03-01") & (e.pub < "2025-09-01")
        te = e.pub >= "2025-09-01"
        info = {"val": ["2025-03-01", "2025-08-31"], "test": ["2025-09-01", str(e.pub.max().date())]}
    else:
        tr_m, va_m, te_m, info = common.chrono_blocks(e.pub, LAG)
        va, te = pd.Series(va_m, index=e.index), pd.Series(te_m, index=e.index)
    pins = pin_index(calls_pins)
    res = []
    for block, m in (("val", va), ("test", te)):
        rows = e[m]
        if len(rows) > 12000:
            rows = rows.sample(12000, random_state=0)
        snap = rows.pub.min() - LAG
        peers = Peers(edges, snap)
        for r in rows.itertuples():
            before = r.pub - LAG
            has_own = len(ix.last("pair", f"{r.buyer}#{r.g}", before, 1)) > 0
            lv = levels(ix, peers, r.buyer, r.g, before)
            subset = "buyer has calls in group" if has_own else "no own calls in group"
            a = e.loc[r.Index]
            for min_own in (1, 2, 3):
                p = predict(ix, lv, min_own)
                for f, sc in score_one(p, a, tf).items():
                    lvl = p.get(f.replace("_in_range", ""), (None, None))[1]
                    res.append((block, f"brief (min_own={min_own})", subset, f, sc, lvl))
            p = predict(ix, [lv[0]] + lv[2:], 1)
            for f, sc in score_one(p, a, tf).items():
                lvl = p.get(f.replace("_in_range", ""), (None, None))[1]
                res.append((block, "brief without peers (min_own=1)", subset, f, sc, lvl))
            p = predict(ix, lv[2:], 1)
            for f, sc in score_one(p, a, tf).items():
                res.append((block, "country x group baseline", subset, f, sc, "country"))
            pin = pins.get(f"{r.buyer}#{r.g}")
            if pin is not None:
                j = pin_before(pin, r.pub, months_min=1)
                if j is not None:
                    pp = dict(predict(ix, lv, 1))
                    pp.update(pin_fields(e_pins(calls_pins), j, pp))
                    for f, sc in score_one(pp, a, tf).items():
                        res.append((block, "brief + PIN", "PIN 1-12 months before", f, sc, "pin"))
                    p0 = predict(ix, lv, 1)
                    for f, sc in score_one(p0, a, tf).items():
                        res.append((block, "brief (min_own=1)", "PIN 1-12 months before", f, sc, None))
    r = pd.DataFrame(res, columns=["block", "method", "subset", "field", "score", "level"])
    return r, info


_PINS = {}


def e_pins(calls_pins):
    if "e" not in _PINS:
        p = calls_pins[calls_pins.kind == "pin"].explode("groups").rename(columns={"groups": "g"})
        _PINS["e"] = p.sort_values("pub").reset_index(drop=True)
    return _PINS["e"]


def pin_index(calls_pins):
    p = e_pins(calls_pins)
    return {k: (g.pub.values, g.index.values) for k, g in p.groupby(p.buyer + "#" + p.g)}


def pin_before(pin, when, months_min=0):
    lo = np.datetime64(when - PIN_WINDOW)
    hi = np.datetime64(when - pd.DateOffset(months=months_min))
    ok = (pin[0] >= lo) & (pin[0] < hi)
    return pin[1][ok][-1] if ok.any() else None


def pin_fields(p, j, hist):
    """What a PIN states overrides history: lots, titles and the value (its range widened to cover history's).
    Its CPV codes do not (backtest: the buyer's own codes match the call more often than the PIN's)."""
    r = p.loc[j]
    out = {}
    if _has(r.value):
        lo, hi = float(r.value) * 0.8, float(r.value) * 1.25
        if "value" in hist:
            lo, hi = min(lo, hist["value"][0][1]), max(hi, hist["value"][0][2])
        out["value"] = ((float(r.value), lo, hi), "pin", [j])
    if _has(r.n_lots):
        out["n_lots"] = (float(r.n_lots), "pin", [j])
    if _has(r.text):
        out["text"] = (r.text, "pin", [j])
    if _has(r.lot_titles):
        out["lot_titles"] = (list(r.lot_titles)[:10], "pin", [j])
    return out


def summarise(r):
    g = (r.groupby(["block", "method", "subset", "field"]).score.agg(["mean", "size"]).reset_index())
    main = r[r.subset != "PIN 1-12 months before"]          # that subset repeats calls already counted
    allsub = main.groupby(["block", "method", "field"]).score.agg(["mean", "size"]).reset_index().assign(subset="all")
    return pd.concat([allsub, g], ignore_index=True)


# ---------------- 4. documents ----------------
WARRANTY = re.compile(r"(warrant|guarant|gwarancj|garanzi|garant|takuu|gewährleist|jamstv|záruk|zaruk|garancia|garantij)", re.I)
MONTHS = re.compile(r"(\d{1,3})\s*(months?|mies|mes[ie]s?|meses|kuukau|månad|måned|monat|mjesec|měsíc|mesiac|hónap|mėnes|"
                    r"years?|lat\b|lata|anni|anos|años|vuo|år\b|jahr|godin|let\b|rok|roky|év)", re.I)
TRADE_IN = re.compile(r"(trade[- ]?in|permuta|odkup|inruil|vaihtohyvity|inbyte|retiro del equipo|ritiro dell|odbiór.{0,30}(starego|używanego))", re.I)
TRAINING = re.compile(r"(training|szkoleni|formazione|formación|formação|koulutu|utbildning|opplæring|schulung|einweisung|obuk|školení)", re.I)
INSTALL = re.compile(r"(installation|instalac|installazion|asennu|montage|uruchomien)", re.I)


def warranty_months(txt):
    out = []
    for m in WARRANTY.finditer(txt):
        w = txt[m.start(): m.start() + 120]
        n = MONTHS.search(w)
        if n:
            v = int(n.group(1))
            u = n.group(2).lower()
            months = v if u[:2] in ("mo", "mi", "me", "ku", "må", "mj", "mě", "hó", "mė") else v * 12
            if 6 <= months <= 120:
                out.append(months)
    return out


def document_flags():
    """Per challenge tender in a medtech group: MDR/IVDR, warranty months, trade-in, training, installation."""
    import duckdb
    ch = common.ROOT.parent / "data/win-before-the-tender-drops/data"
    con = duckdb.connect()
    n = con.sql(f"""select tender_id::varchar tender_id, any_value(buyer_name) buyer_name, any_value(country) country,
                    flatten(list(cpv_codes)) cpvs, min(published_at) pub, any_value(url) url
                    from '{ch}/notices.parquet' group by tender_id""").df()
    n["groups"] = n.cpvs.apply(lambda cs: panel.cpv_groups(list(cs) if cs is not None else []))
    n = n[n.groups.str.len() > 0]
    ids = ",".join(f"'{t}'" for t in n.tender_id)
    rows = []
    for tid, txt in con.sql(f"select tender_id::varchar, text from '{ch}/documents.parquet' "
                            f"where tender_id::varchar in ({ids}) and text is not null").fetchall():
        w = warranty_months(txt)
        rows.append((tid, "2017/745" in txt, "2017/746" in txt, bool(TRADE_IN.search(txt)), bool(TRAINING.search(txt)),
                     bool(INSTALL.search(txt)), w))
    d = pd.DataFrame(rows, columns=["tender_id", "mdr", "ivdr", "trade_in", "training", "installation", "warranty"])
    d = d.groupby("tender_id").agg(mdr=("mdr", "any"), ivdr=("ivdr", "any"), trade_in=("trade_in", "any"),
                                   training=("training", "any"), installation=("installation", "any"),
                                   warranty=("warranty", lambda s: [x for l in s for x in l]), n_docs=("mdr", "size"))
    d["warranty_m"] = d.warranty.apply(lambda w: float(np.median(w)) if w else np.nan)
    d = d.drop(columns="warranty").join(n.set_index("tender_id"), how="inner")
    d["country"] = d.country.replace({"GR": "EL", "UK": "GB"})
    d["buyer"] = d.country.fillna("XX") + "|" + d.buyer_name.apply(panel.norm_name).fillna("")
    d = d.explode("groups").rename(columns={"groups": "g"})
    log(f"documents: {len(d):,} tender x group rows with medtech documents")
    return d


# ---------------- 5. briefs for 2027 ----------------
REG = ("Legacy devices under the old directives may stay on the market until 31 Dec 2027 (class III, IIb implantable) "
       "or 31 Dec 2028 (other classes) under Regulation (EU) 2023/607")
LEVEL_TEXT = {"buyer": "the buyer's own calls", "peers": "similar buyers' calls (graph peers)",
              "country": "calls in this group in the country", "europe": "calls in this group in Europe", "pin": "the PIN"}


def src(ix, rows, n=3):
    e = ix.e
    return [{"pubno": e.pubno.values[i], "date": str(pd.Timestamp(e.pub.values[i]).date()),
             "url": TED_URL.format(e.pubno.values[i])} for i in list(rows)[:n]]


def fmt_eur(v):
    return f"EUR {v / 1e6:.1f}M" if v >= 1e6 else f"EUR {v / 1e3:.0f}k"


def brief_for(t, ix, peers, pins, pe, docs_pair, docs_group, min_own):
    g = t.cpv4
    lv = levels(ix, peers, t.buyer, g, CUT)
    p = predict(ix, lv, min_own)
    pin = pins.get(f"{t.buyer}#{g}")
    j = pin_before(pin, CUT) if pin is not None else None
    if j is not None:
        p.update(pin_fields(pe, j, p))
    lines = []

    def line(key, text, f=None, sources=None, level=None):
        if f is not None and f in p:
            level, rows = p[f][1], p[f][2]
            sources = (src(ix, rows) if level != "pin" else
                       [{"pubno": pe.pubno[r], "date": str(pe.pub[r].date()), "url": TED_URL.format(pe.pubno[r])} for r in rows])
        sources = [x for x in sources or [] if isinstance(x.get("url"), str) and x["url"].startswith("http")]
        lines.append({"field": key, "text": text, "level": level, "sources": sources})

    win = t.expected_window if isinstance(t.expected_window, str) else "within 12 months"
    dl = (f"; tenders due about {p['deadline_d'][0]:.0f} days after publication (as in "
          f"{LEVEL_TEXT[p['deadline_d'][1]]})") if "deadline_d" in p else ""
    line("timeline", f"Expected publication {win} (p = {t.p_call_12m:.2f} within 12 months){dl}",
         sources=[{"url": u} for u in str(t.evidence_urls).split()[:2]] if isinstance(t.evidence_urls, str) else [],
         level="step 2 signals")
    if j is not None:
        r = pe.loc[j]
        line("announced", f"Announced in a PIN of {r.pub:%Y-%m}: \"{redact(str(r.title))[:160]}\"", sources=[
            {"pubno": r.pubno, "date": str(r.pub.date()), "url": TED_URL.format(r.pubno)}], level="pin")
    if "proc_type" in p:
        fw = p.get("framework", (None,))[0]
        pt = PROC.get(p['proc_type'][0], p['proc_type'][0])
        line("procedure", f"{pt[:1].upper() + pt[1:]} procedure"
             + ("" if fw is None else ", framework agreement" if fw else ", not a framework"), "proc_type")
    if "n_lots" in p:
        n = p["n_lots"][0]
        lt = p.get("lot_titles", ([],))[0]
        line("lots", f"About {n:.0f} lot{'s' if n >= 1.5 else ''}" + (f"; e.g. {'; '.join(lt[:5])}" if lt else ""), "n_lots")
    if "cpvs" in p:
        line("cpv", "Main CPV codes: " + ", ".join(p["cpvs"][0]), "cpvs")
    if "price_only" in p or "price_weight" in p:
        if p.get("price_only", (None,))[0]:
            txt = "Lowest price only"
        elif "price_weight" in p:
            w = p["price_weight"][0]
            txt = f"Price {w:.0f} / quality {100 - w:.0f}"
        else:
            txt = "Price and quality"
        if "quality_names" in p and not p.get("price_only", (False,))[0]:
            txt += "; quality criteria such as " + ", ".join(redact(q) for q in p["quality_names"][0])
        line("award", txt, "price_weight" if "price_weight" in p else "price_only")
    if "sel_types" in p:
        det = Counter(x for i in p["sel_types"][2] for x in ix.e.sel_detail.values[i])
        line("selection", "Selection criteria: " + "; ".join(SEL.get(s, s) for s in p["sel_types"][0] if s != "other")
             + (f" (asked as: {', '.join(x for x, _ in det.most_common(4))})" if det else ""), "sel_types")
        ex = [ix.e.sel_desc.values[i] for i in p["sel_types"][2] if isinstance(ix.e.sel_desc.values[i], str)]
        if ex:
            lines[-1]["example"] = ex[0][:300]
    if "value" in p:
        med, lo, hi = p["value"][0]
        rng = kg.amount_range(med)
        line("value", f"Estimated value about {fmt_eur(med)} (range {fmt_eur(lo)} to {fmt_eur(hi)}; TenderKG range: {rng})",
             "value")
    extra = []
    if "duration_m" in p:
        extra.append(f"contract about {p['duration_m'][0]:.0f} months")
    if "sme" in p:
        extra.append("lots suitable for SMEs" if p["sme"][0] else "not marked SME-suitable")
    if extra:
        txt = "; ".join(extra)
        line("contract", txt[:1].upper() + txt[1:], "duration_m" if "duration_m" in p else "sme")
    dp = docs_pair.get(f"{t.buyer}#{g}")
    dg = docs_group.get(g)
    if dp is not None:
        req = []
        if dp.mdr:
            req.append("CE marking under MDR 2017/745")
        if dp.ivdr:
            req.append("IVDR 2017/746")
        if np.isfinite(dp.warranty_m):
            req.append(f"warranty about {dp.warranty_m:.0f} months")
        if dp.trade_in:
            req.append("trade-in or removal of old equipment")
        if dp.training:
            req.append("staff training")
        if dp.installation:
            req.append("installation")
        if req:
            line("requirements", "From the buyer's 2026 documents: " + "; ".join(req), sources=[{"url": dp.url}],
                 level="buyer documents")
    if dg is not None:
        line("regulation", f"{dg['mdr']:.0%} of 2026 calls in this group with documents cite MDR 2017/745"
             + (f", {dg['ivdr']:.0%} IVDR 2017/746" if dg["ivdr"] >= 0.05 else "")
             + (f"; median warranty asked {dg['warranty_m']:.0f} months" if np.isfinite(dg["warranty_m"]) else "")
             + f". {REG}.", sources=[{"url": "https://eur-lex.europa.eu/eli/reg/2023/607/oj"}], level="group documents")
    core = [l for l in lines if l["field"] in ("procedure", "lots", "award", "selection", "value", "contract")]
    own = sum(1 for l in core if l["level"] in ("buyer", "pin"))
    conf = "high" if own >= 4 else "medium" if own >= 2 or any(l["level"] == "peers" for l in lines) else "low"
    value = p.get("value", ((np.nan, np.nan, np.nan),))[0]
    return {"tender_id": t.tender_id, "buyer_name": t.buyer_name, "country": t.country, "cpv_group": t.cpv_group,
            "deal_type": t.deal_type, "confidence": conf, "lines": lines,
            "value_median_eur": value[0], "value_low_eur": value[1], "value_high_eur": value[2],
            "amount_range": kg.amount_range(value[0]) if np.isfinite(value[0]) else None}


def render(b):
    out = [f"Predicted call brief: {b['buyer_name']} ({b['country']}), {b['cpv_group']}. Confidence: {b['confidence']}."]
    for l in b["lines"]:
        s = ", ".join(x.get("pubno") or x["url"] for x in l["sources"][:3])
        lvl = LEVEL_TEXT.get(l["level"], l["level"])
        out.append(f"- {l['text']}" + (f" [from {lvl}: {s}]" if s or lvl else ""))
        if l.get("example"):
            out.append(f"    e.g. \"{l['example'][:200]}\"")
    return "\n".join(out)


def build_briefs():
    OUT.mkdir(parents=True, exist_ok=True)
    cp = load_calls()
    calls = cp[cp.kind == "call"]
    ix = Index(calls)
    log(f"index: {len(ix.e):,} call x group rows, {calls.pub.min().date()} to {calls.pub.max().date()}")
    tf = TfidfVectorizer(min_df=3, max_df=0.3, ngram_range=(1, 2), sublinear_tf=True, max_features=300_000)
    tf.fit(cp.text.str.lower())
    edges = inc.edges(pd.read_parquet(common.DATA / "ted_buyer_notices.parquet"))
    # backtest
    r, info = backtest(ix, edges, cp, tf)
    s = summarise(r)
    s.to_csv(OUT / "step6_backtest.csv", index=False)
    v = s[(s.block == "val") & (s.subset == "all") & s.method.str.startswith("brief") & (s.method != "brief + PIN")]
    best = v.groupby("method")["mean"].mean().idxmax()
    min_own = int(re.search(r"\d", best).group())
    use_peers = "without peers" not in best
    log(f"validation picks {best}")
    levels_used = (r[(r.block == "test") & (r.method == best)].groupby(["subset", "field"])["level"]
                   .value_counts(normalize=True).round(3))
    # briefs for 2027
    t = pd.read_csv(common.RESULTS / "step5" / "step5_tenders_2027.csv")
    t = t[t.cpv_group != "any medtech"].copy()
    t["cpv4"] = t.cpv_group.str[:4]
    peers = Peers(edges, CUT) if use_peers else None
    pins = pin_index(cp)
    pe = e_pins(cp)
    d = document_flags()
    docs_pair = {k: g.sort_values("pub").iloc[-1] for k, g in d.groupby(d.buyer + "#" + d.g)}
    docs_group = {g: {"mdr": x.mdr.mean(), "ivdr": x.ivdr.mean(), "warranty_m": x.warranty_m.median()}
                  for g, x in d.groupby("g")}
    briefs = [brief_for(x, ix, peers, pins, pe, docs_pair, docs_group, min_own) for x in t.itertuples()]
    with open(OUT / "step6_briefs_2027.jsonl", "w") as fh:
        for b in briefs:
            fh.write(json.dumps(b, ensure_ascii=False, default=str) + "\n")
    flat = pd.DataFrame([{**{k: v for k, v in b.items() if k != "lines"},
                          **{l["field"]: l["text"] for l in b["lines"]},
                          "sources": " ".join(dict.fromkeys(x["url"] for l in b["lines"] for x in l["sources"]
                                                             if isinstance(x.get("url"), str)))[:2000],
                          "brief_text": render(b)} for b in briefs])
    flat.to_csv(OUT / "step6_briefs_2027.csv", index=False)
    add_to_graph(flat)
    summary(s, info, best, levels_used, flat, d)


def add_to_graph(flat):
    """CallBrief and Amount nodes in the step-5 graph, and a short brief in the company feed."""
    G = common.RESULTS / "step5"
    nodes, edges = pd.read_parquet(G / "graph_nodes.parquet"), pd.read_parquet(G / "graph_edges.parquet")
    nodes = nodes[~nodes.label.isin(["CallBrief", "Amount"])]
    edges = edges[~edges.type.isin(["HAS_BRIEF", "HAS_AMOUNT"])]
    nb = pd.DataFrame({"id": "CB|" + flat.tender_id, "label": "CallBrief", "name": "Call brief: " + flat.buyer_name,
                       "attrs": [json.dumps({"confidence": c, "text": tx}, ensure_ascii=False)
                                 for c, tx in zip(flat.confidence, flat.brief_text)]})
    am = flat.amount_range.dropna().unique()
    na = pd.DataFrame({"id": "A|" + am, "label": "Amount", "name": am, "attrs": "{}"})
    eb = pd.DataFrame({"src": flat.tender_id, "type": "HAS_BRIEF", "dst": "CB|" + flat.tender_id, "attrs": "{}"})
    fa = flat.dropna(subset=["amount_range"])
    ea = pd.DataFrame({"src": fa.tender_id, "type": "HAS_AMOUNT", "dst": "A|" + fa.amount_range,
                       "attrs": [json.dumps({"median_eur": round(v)}) for v in fa.value_median_eur]})
    pd.concat([nodes, nb, na], ignore_index=True).to_parquet(G / "graph_nodes.parquet", index=False)
    pd.concat([edges, eb, ea], ignore_index=True).to_parquet(G / "graph_edges.parquet", index=False)
    neo = G / "neo4j"
    nb.rename(columns={"id": "id:ID"}).assign(**{":LABEL": "CallBrief"}).to_csv(neo / "nodes_CallBrief.csv", index=False)
    na.rename(columns={"id": "id:ID"}).assign(**{":LABEL": "Amount"}).to_csv(neo / "nodes_Amount.csv", index=False)
    eb.rename(columns={"src": ":START_ID", "dst": ":END_ID", "type": ":TYPE"}).to_csv(neo / "rels_HAS_BRIEF.csv", index=False)
    ea.rename(columns={"src": ":START_ID", "dst": ":END_ID", "type": ":TYPE"}).to_csv(neo / "rels_HAS_AMOUNT.csv", index=False)
    f = pd.read_csv(G / "step5_company_feed_2027.csv")
    short = flat.set_index("tender_id")
    cols = [c for c in ["procedure", "lots", "award", "value"] if c in short]
    f["call_brief"] = f.tender_id.map(short[cols].apply(lambda r: " | ".join(x for x in r if isinstance(x, str)), axis=1))
    f["brief_confidence"] = f.tender_id.map(short.confidence)
    f.to_csv(G / "step5_company_feed_2027.csv", index=False)


def summary(s, info, best, levels_used, flat, d):
    te = s[(s.block == "test")]
    piv = te.pivot_table(index=["subset", "field"], columns="method", values="mean").round(3)
    n = te.pivot_table(index=["subset", "field"], columns="method", values="size")
    out = {"scheme": common.SCHEME, "lag_months": 6, "blocks": info, "chosen": best,
           "test": {f"{a} | {b}": {m: v for m, v in row.items() if pd.notna(v)} for (a, b), row in piv.iterrows()},
           "test_n": {f"{a} | {b}": {m: int(v) for m, v in row.items() if pd.notna(v)} for (a, b), row in n.iterrows()},
           "levels_used_test": {f"{a} | {b} | {c}": float(v) for (a, b, c), v in levels_used.items()},
           "briefs_2027": {"n": int(len(flat)), "confidence": flat.confidence.value_counts().to_dict(),
                           "with_value": float(flat.value_median_eur.notna().mean()),
                           "with_pin": float(flat.get("announced", pd.Series(dtype=str)).notna().mean()),
                           "with_buyer_documents": float(flat.get("requirements", pd.Series(dtype=str)).notna().mean())},
           "documents": {"tender_group_rows": int(len(d)), "mdr_share": float(d.mdr.mean()), "ivdr_share": float(d.ivdr.mean()),
                         "warranty_found": float(d.warranty_m.notna().mean()), "trade_in": float(d.trade_in.mean())},
           "fields": {"proc_type": "procedure type, exact", "framework": "framework or not", "price_only": "lowest price only or not",
                      "sme": "SME-suitable or not", "n_lots": "lots in the same bucket (1, 2-5, 6-20, >20)",
                      "duration_m": "duration within 25% (at least 3 months)", "deadline_d": "deadline within 7 days",
                      "price_weight": "price weight within 10 points", "value": "estimate within a factor of 2",
                      "value_in_range": "actual value inside the predicted range", "cpvs": "a predicted 8-digit CPV among the call's",
                      "sel_types": "Jaccard of selection criteria types", "quality_names": "a predicted quality criterion name used",
                      "text": "TF-IDF cosine, predicted titles vs the call's title and lot titles"}}
    (OUT / "step6_summary.json").write_text(json.dumps(out, indent=2, default=str))
    log(piv.to_string())
