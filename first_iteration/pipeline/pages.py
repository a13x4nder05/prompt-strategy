"""Self-contained HTML pages: the 2027 feed, the quiet pairs and whiteboard step 3.

Stages (run with `python run.py <stage>`): feed_page, quiet_pairs_page, step3_page, foresight_page.
"""
import json, pathlib
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------------
# feed_page  (was code/14_build_feed_page.py)
# ----------------------------------------------------------------------------------------------------
def feed_page():
    """Step 14: build a standalone HTML page to explore the 2027 feed (first_iteration/feed_2027.html).

Reads results/buyer_level/feed_2027_probable.csv and feed_2027_early_warnings.csv, and the headline scores
from model_summary.json, and writes one self-contained file: data, styles and scripts inline, no library,
works offline. Rerun after step 9 to refresh it.

    Former code/14_build_feed_page.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = ROOT / "results" / "buyer_level"
    OUT = ROOT / "feed_2027.html"


    def window_mid(w):
        if not isinstance(w, str) or " to " not in w:
            return ""
        a, b = (pd.Period(x, "M") for x in w.split(" to "))
        return str(a + (b - a).n // 2)


    def build_rows():
        p = pd.read_csv(RES / "feed_2027_probable.csv")
        e = pd.read_csv(RES / "feed_2027_early_warnings.csv")
        u = pd.concat([p, e]).drop_duplicates(subset=["buyer_name", "country", "cpv_group"])
        u["mid"] = u.expected_window.apply(window_mid)
        u = u.sort_values("opportunity_score", ascending=False).reset_index(drop=True)
        r3 = lambda s: s.round(3).where(s.notna(), None)
        cols = {"b": u.buyer_name, "c": u.country, "n": u.nuts2.fillna(""), "g": u.cpv_group.str.strip(),
                "p6": r3(u.p_call_6m), "p12": r3(u.p_call_12m), "w": u.expected_window, "m": u.mid,
                "ev": u.evidence.fillna(""), "s": u.stage, "inc": u.incumbent.fillna(""), "pk": r3(u.p_incumbent_keeps),
                "sb": r3(u.single_bid_rate), "o": r3(u.opportunity_score), "q": u.quiet_pair.astype(int),
                "ch": u.buyer_in_challenge_data.astype(int)}
        keys = list(cols)
        rows = [[None if (isinstance(v, float) and pd.isna(v)) else v for v in rec] for rec in zip(*[cols[k] for k in keys])]
        return keys, rows


    def summary():
        s = json.loads((RES / "model_summary.json").read_text())
        m = s["main"]["y12"]
        return {"auc": m["A_plus_Bd_Br"]["auc"], "ap_quiet": m["A"]["quiet_avg_precision"],
                "ap_quiet_base": m["freq_baseline"]["quiet_avg_precision"], "quiet_base": m["A"]["quiet_base_rate"],
                "coverage": m["coverage_of_calls_by_known_pairs"], "keep_rate": s["incumbent_model"]["keep_rate_test"],
                "pairs_scored": sum(s["feed_stages"].values())}


    TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tender Foresight 2027 Feed</title>
<style>
/* Layout: header with the finding, filter bar, three linked charts, then the ranked table. */
:root{
  --bg:#f6f7f8;--panel:#ffffff;--fg:#17202a;--muted:#5d6b78;--line:#dde3e8;
  --accent:#0b6e75;--accent-soft:#d7eeef;--warm:#b4561f;--warm-soft:#f7e3d6;--grey:#9aa6b0;
  --ok:#2f7d4f;--font:"Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif;--display:"Space Grotesk","Inter","Segoe UI",sans-serif;
  color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#11171c;--panel:#182129;--fg:#e3e9ee;--muted:#98a6b2;--line:#2a3640;
  --accent:#4fc0c7;--accent-soft:#173539;--warm:#ee9a62;--warm-soft:#3b2717;--grey:#5f6d78;--ok:#6cc08f;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 var(--font);
  padding:32px max(16px,env(safe-area-inset-right)) 64px max(16px,env(safe-area-inset-left))}
.wrap{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:28px}
h1,h2{font-family:var(--display);margin:0;text-wrap:balance;letter-spacing:-.01em}
h1{font-size:clamp(26px,4vw,36px);font-weight:700}
h2{font-size:17px;font-weight:600}
p{margin:0;max-width:78ch}
a{color:var(--accent)}
.eyebrow{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.muted{color:var(--muted);font-size:13px}
b,.num{font-variant-numeric:tabular-nums}
header{display:flex;flex-direction:column;gap:10px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:2px;min-width:0}
.kpi .v{font-family:var(--display);font-size:28px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .l{font-size:12.5px;color:var(--muted)}
.filters{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);
  display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--panel)}
.seg button{border:0;background:transparent;color:var(--fg);font:inherit;font-size:13px;padding:7px 12px;cursor:pointer}
.seg button+button{border-left:1px solid var(--line)}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--panel)}
select,input[type=search]{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px;min-width:0}
input[type=search]{flex:1 1 200px}
label.chk{font-size:13px;display:inline-flex;gap:6px;align-items:center;color:var(--muted)}
button:focus-visible,select:focus-visible,input:focus-visible,th:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.count{margin-left:auto;font-size:13px;color:var(--muted)}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:16px}
.chart{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:8px;min-width:0;position:relative}
.chart svg{display:block;width:100%}
.chart text{font:12px var(--font);fill:var(--muted)}
.chart text.lab{fill:var(--fg)}
.chart .bar{fill:var(--accent);cursor:pointer}
.chart .bar.early{fill:var(--warm)}
.chart .bar:hover,.chart .bar.sel{opacity:.75}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);box-shadow:0 4px 14px rgba(0,0,0,.15);
  border-radius:6px;padding:6px 9px;font-size:12px;max-width:240px;z-index:3}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;font-weight:600;color:var(--muted);white-space:nowrap;cursor:pointer;user-select:none;position:sticky;top:0;background:var(--panel)}
th[aria-sort="descending"]::after{content:" ↓"}th[aria-sort="ascending"]::after{content:" ↑"}
td.num,th.num{text-align:right;white-space:nowrap}
td.buyer{min-width:200px}td.ev{min-width:260px;color:var(--muted)}td.g{min-width:140px}
tbody tr:hover{background:var(--accent-soft)}
.pill{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:999px;white-space:nowrap;border:1px solid var(--line)}
.pill.outstanding{background:var(--accent-soft);border-color:transparent}
.pill.incumbent{background:transparent;color:var(--muted)}
.pill.early{background:var(--warm-soft);border-color:transparent}
.meter{display:inline-block;width:46px;height:6px;border-radius:3px;background:var(--line);vertical-align:middle;margin-left:6px;overflow:hidden}
.meter i{display:block;height:100%;background:var(--accent)}
.pager{display:flex;gap:8px;align-items:center;justify-content:flex-end;font-size:13px;color:var(--muted)}
.pager button{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
.pager button:disabled{opacity:.4;cursor:default}
details{border-top:1px solid var(--line);padding-top:14px;font-size:13.5px;color:var(--muted)}
summary{cursor:pointer;color:var(--fg);font-weight:600}
dl{display:grid;grid-template-columns:minmax(0,max-content) minmax(0,1fr);gap:8px 18px;margin:12px 0 0}
dt{color:var(--fg)}dd{margin:0}
@media (max-width:560px){dl{grid-template-columns:minmax(0,1fr)}.count{margin-left:0}}
@media (prefers-reduced-motion:no-preference){.seg button,.pill,tbody tr{transition:background .12s}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <span class="eyebrow">PromptHack 05 · Win before the tender drops · Medtech, Europe · cutoff 1 Dec 2026 · <a href="quiet_pairs_2027.html">all quiet pairs</a></span>
  <h1>Tender Foresight 2027 Feed</h1>
  <p>Public buyers and medtech categories likely to publish a call for tender in 2027, ranked by opportunity: the chance of a call within 12 months times the chance that the current supplier does not keep the contract. Early warnings are buyers that have been quiet for a year; the model finds those at an average precision of <b id="s-apq"></b>, against <b id="s-apb"></b> for ranking by past volume.</p>
</header>

<section class="kpis" aria-label="Headline figures">
  <div class="kpi"><span class="v" id="k-prob"></span><span class="l">Probable calls (12-month chance ≥ 0.5)</span></div>
  <div class="kpi"><span class="v" id="k-out"></span><span class="l">Outstanding: open for new suppliers</span></div>
  <div class="kpi"><span class="v" id="k-inc"></span><span class="l">Incumbent likely to keep the contract</span></div>
  <div class="kpi"><span class="v" id="k-early"></span><span class="l">Early warnings: quiet for a year, chance ≥ 0.3</span></div>
  <div class="kpi"><span class="v" id="k-cty"></span><span class="l">Countries</span></div>
</section>

<div class="filters" role="search">
  <div class="seg" role="group" aria-label="Which calls">
    <button type="button" data-view="all" aria-pressed="true">All</button>
    <button type="button" data-view="outstanding" aria-pressed="false">Outstanding</button>
    <button type="button" data-view="early" aria-pressed="false">Early warnings</button>
    <button type="button" data-view="incumbent" aria-pressed="false">Incumbent renewals</button>
  </div>
  <select id="f-country" aria-label="Country"><option value="">All countries</option></select>
  <select id="f-cpv" aria-label="CPV group"><option value="">All CPV groups</option></select>
  <input type="search" id="f-q" placeholder="Search buyer or incumbent" aria-label="Search buyer or incumbent">
  <label class="chk"><input type="checkbox" id="f-ch"> Buyers in the challenge data</label>
  <span class="count" id="count" aria-live="polite"></span>
</div>

<section class="charts">
  <div class="chart" id="ch-country"><h2>By country</h2><p class="muted">Click a bar to filter.</p><div class="plot"></div></div>
  <div class="chart" id="ch-cpv"><h2>By CPV group</h2><p class="muted">Click a bar to filter.</p><div class="plot"></div></div>
  <div class="chart" id="ch-time"><h2>When the call is expected</h2><p class="muted">Middle of the expected window, by quarter.</p><div class="plot"></div></div>
</section>
<div class="legend"><span><i class="sw" style="background:var(--accent)"></i>Active pairs</span><span><i class="sw" style="background:var(--warm)"></i>Early warnings (quiet for a year)</span></div>

<section>
  <div class="tablewrap">
    <table id="tbl">
      <thead><tr>
        <th class="num" data-k="rank" tabindex="0">#</th>
        <th data-k="b" tabindex="0">Buyer</th>
        <th data-k="c" tabindex="0">Country</th>
        <th data-k="g" tabindex="0">CPV group</th>
        <th class="num" data-k="p12" tabindex="0">Chance 12 mo</th>
        <th class="num" data-k="p6" tabindex="0">Chance 6 mo</th>
        <th data-k="w" tabindex="0">Expected window</th>
        <th data-k="s" tabindex="0">Stage</th>
        <th data-k="inc" tabindex="0">Incumbent</th>
        <th class="num" data-k="pk" tabindex="0">Keeps it</th>
        <th class="num" data-k="sb" tabindex="0">Single-bid rate</th>
        <th data-k="ev" tabindex="0">Evidence</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>
  <div class="pager"><button type="button" id="prev">Previous</button><span id="page"></span><button type="button" id="next">Next</button></div>
</section>

<details>
  <summary>How to read this page</summary>
  <dl>
    <dt>Pair</dt><dd>One public buyer and one 4-digit medtech CPV group. Buyers are matched by country and normalised name.</dd>
    <dt>Chance 12 mo / 6 mo</dt><dd>Model probability that the buyer publishes a medtech call in that group within 12 or 6 months of 1 December 2026. Backtested on 2025: AUC <b id="d-auc"></b>.</dd>
    <dt>Early warning</dt><dd>The pair had no call in the last 12 months (base rate <b id="d-qb"></b>), yet the model gives it a chance of 0.3 or more. These are the calls competitors are least likely to expect.</dd>
    <dt>Stage</dt><dd>Outstanding: open for new suppliers. Incumbent renewal: the current supplier's chance of keeping the contract is 0.5 or more; on average the main earlier supplier keeps it only <b id="d-keep"></b> of the time.</dd>
    <dt>Expected window</dt><dd>A rule, not a model: a contract end within 15 months sets it (re-tender 3 to 9 months before), otherwise the pair's usual interval, plus or minus 3 months.</dd>
    <dt>Single-bid rate</dt><dd>Share of the pair's past awards that drew one bid. High values mean little competition.</dd>
    <dt>Limits</dt><dd>Only <b id="d-cov"></b> of calls come from pairs with TED history, so buyers new to TED are missing. The 0.5 and 0.3 thresholds are placeholders. No contact details are used.</dd>
    <dt>Source</dt><dd>first_iteration/results/buyer_level, built by code/14_build_feed_page.py from TED notices Nov 2016 to Nov 2026.</dd>
  </dl>
</details>
</div>

<script>
const K = __KEYS__;
const RAW = __ROWS__;
const S = __SUMMARY__;
const rows = RAW.map((r, i) => { const o = {rank: i + 1}; K.forEach((k, j) => o[k] = r[j]); return o; });
const fmt = {
  int: (v) => v.toLocaleString('en-US'),
  pct: (v) => Math.round(v * 100) + '%',
  dec: (v) => v == null ? '—' : v.toFixed(2),
};
const stageOf = (r) => r.s === 'incumbent renewal' ? 'incumbent' : (r.q ? 'early' : 'outstanding');
const isEarly = (r) => r.q === 1 && r.p12 >= 0.3 && r.s !== 'incumbent renewal';
const state = {view: 'all', country: '', cpv: '', q: '', ch: false, sort: 'rank', dir: 1, page: 0};
const PAGE = 50;

function setText(id, t) { const e = document.getElementById(id); if (e) e.textContent = t; }
setText('s-apq', S.ap_quiet.toFixed(2)); setText('s-apb', S.ap_quiet_base.toFixed(2));
setText('d-auc', S.auc.toFixed(2)); setText('d-qb', fmt.pct(S.quiet_base)); setText('d-keep', fmt.pct(S.keep_rate));
setText('d-cov', fmt.pct(S.coverage));
const probable = rows.filter((r) => r.s !== 'below threshold');
setText('k-prob', fmt.int(probable.length));
setText('k-out', fmt.int(rows.filter((r) => r.s === 'outstanding').length));
setText('k-inc', fmt.int(rows.filter((r) => r.s === 'incumbent renewal').length));
setText('k-early', fmt.int(rows.filter(isEarly).length));
setText('k-cty', fmt.int(new Set(rows.map((r) => r.c)).size));

function fillSelect(id, values) {
  const sel = document.getElementById(id);
  values.forEach((v) => sel.append(new Option(v, v)));
}
fillSelect('f-country', [...new Set(rows.map((r) => r.c))].sort());
fillSelect('f-cpv', [...new Set(rows.map((r) => r.g))].sort());

function filtered() {
  const q = state.q.trim().toLowerCase();
  return rows.filter((r) =>
    (state.view === 'all' ? r.s !== 'below threshold' || isEarly(r) :
     state.view === 'early' ? isEarly(r) :
     state.view === 'outstanding' ? r.s === 'outstanding' : r.s === 'incumbent renewal') &&
    (!state.country || r.c === state.country) && (!state.cpv || r.g === state.cpv) &&
    (!state.ch || r.ch === 1) &&
    (!q || r.b.toLowerCase().includes(q) || (r.inc || '').toLowerCase().includes(q)));
}

const SVGNS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
  if (parent) parent.append(e);
  return e;
}

function tipFor(box) {
  let t = box.querySelector('.tip');
  if (!t) { t = document.createElement('div'); t.className = 'tip'; t.hidden = true; box.append(t); }
  return t;
}
function showTip(box, ev, text) {
  const t = tipFor(box), r = box.getBoundingClientRect();
  t.textContent = text; t.hidden = false;
  t.style.left = Math.min(ev.clientX - r.left + 12, r.width - t.offsetWidth - 4) + 'px';
  t.style.top = (ev.clientY - r.top + 14) + 'px';
}

/* Horizontal stacked bars: active part and early-warning part, labels above each bar. */
function hbars(id, groups, selected, onPick) {
  const box = document.getElementById(id), plot = box.querySelector('.plot');
  const W = Math.max(260, plot.clientWidth), valW = 52, barH = 10, rowH = 30;
  const max = Math.max(1, ...groups.map((g) => g.total));
  const H = groups.length * rowH + 4;
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': box.querySelector('h2').textContent});
  groups.forEach((g, i) => {
    const y = i * rowH;
    const t = el('text', {x: 0, y: y + 11, class: 'lab'}, svg); t.textContent = g.label;
    const sx = (W - valW) / max, wa = g.active * sx, we = g.early * sx;
    const cls = g.key === selected ? ' sel' : '';
    const a = el('rect', {x: 0, y: y + 16, width: Math.max(wa, g.active ? 1 : 0), height: barH, rx: 2, class: 'bar' + cls}, svg);
    const b = el('rect', {x: wa, y: y + 16, width: Math.max(we, g.early ? 1 : 0), height: barH, rx: 2, class: 'bar early' + cls}, svg);
    const v = el('text', {x: W, y: y + 25, 'text-anchor': 'end', class: 'lab'}, svg); v.textContent = fmt.int(g.total);
    const hit = el('rect', {x: 0, y: y + 2, width: W, height: rowH - 2, fill: 'transparent', style: 'cursor:pointer'}, svg);
    const tip = `${g.label}: ${fmt.int(g.total)} pairs (${fmt.int(g.early)} early warnings)`;
    hit.addEventListener('pointermove', (ev) => showTip(box, ev, tip));
    hit.addEventListener('pointerleave', () => { tipFor(box).hidden = true; });
    if (onPick) hit.addEventListener('click', () => onPick(g.key));
  });
  plot.replaceChildren(svg);
}

function group(list, keyFn, labelFn) {
  const m = new Map();
  list.forEach((r) => { const k = keyFn(r); if (!k) return;
    const g = m.get(k) || {key: k, label: labelFn ? labelFn(k) : k, active: 0, early: 0, total: 0};
    isEarly(r) ? g.early++ : g.active++; g.total++; m.set(k, g); });
  return [...m.values()];
}

function drawCharts(list) {
  hbars('ch-country', group(list, (r) => r.c).sort((a, b) => b.total - a.total).slice(0, 12), state.country,
    (k) => { state.country = state.country === k ? '' : k; document.getElementById('f-country').value = state.country; state.page = 0; render(); });
  hbars('ch-cpv', group(list, (r) => r.g).sort((a, b) => b.total - a.total), state.cpv,
    (k) => { state.cpv = state.cpv === k ? '' : k; document.getElementById('f-cpv').value = state.cpv; state.page = 0; render(); });
  const qkey = (r) => { if (!r.m) return '9'; const [y, mo] = r.m.split('-').map(Number);
    return y >= 2028 ? '8' : y < 2027 ? '0' : String(Math.ceil(mo / 3)); };
  const QL = {'0': 'Dec 2026', '1': 'Jan–Mar 2027', '2': 'Apr–Jun 2027', '3': 'Jul–Sep 2027', '4': 'Oct–Dec 2027',
              '8': '2028 or later', '9': 'No window, within 12 months'};
  hbars('ch-time', group(list, qkey, (k) => QL[k]).sort((a, b) => a.key.localeCompare(b.key)), null, null);
}

function td(tr, text, cls) { const c = document.createElement('td'); c.textContent = text; if (cls) c.className = cls; tr.append(c); return c; }

function drawTable(list) {
  const k = state.sort, d = state.dir;
  const sorted = [...list].sort((a, b) => {
    const x = a[k], y = b[k];
    if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
    return (typeof x === 'number' ? x - y : String(x).localeCompare(String(y))) * d;
  });
  const pages = Math.max(1, Math.ceil(sorted.length / PAGE));
  state.page = Math.min(state.page, pages - 1);
  const slice = sorted.slice(state.page * PAGE, state.page * PAGE + PAGE);
  const tb = document.querySelector('#tbl tbody');
  tb.replaceChildren(...slice.map((r) => {
    const tr = document.createElement('tr');
    td(tr, r.rank, 'num'); td(tr, r.b, 'buyer'); td(tr, r.c); td(tr, r.g, 'g');
    const p = td(tr, fmt.dec(r.p12), 'num'); const m = document.createElement('span'); m.className = 'meter';
    const f = document.createElement('i'); f.style.width = Math.round((r.p12 || 0) * 100) + '%'; m.append(f); p.append(m);
    td(tr, fmt.dec(r.p6), 'num'); td(tr, r.w);
    const st = stageOf(r), sc = td(tr, ''); const pill = document.createElement('span');
    pill.className = 'pill ' + st;
    pill.textContent = st === 'incumbent' ? 'Incumbent renewal' : st === 'early' ? 'Early warning' : 'Outstanding';
    sc.append(pill);
    td(tr, r.inc || '—'); td(tr, fmt.dec(r.pk), 'num'); td(tr, r.sb == null ? '—' : fmt.pct(r.sb), 'num'); td(tr, r.ev || '—', 'ev');
    return tr;
  }));
  document.querySelectorAll('#tbl th').forEach((th) => th.setAttribute('aria-sort', th.dataset.k === k ? (d > 0 ? 'ascending' : 'descending') : 'none'));
  document.getElementById('page').textContent = `Page ${state.page + 1} of ${pages}`;
  document.getElementById('prev').disabled = state.page === 0;
  document.getElementById('next').disabled = state.page >= pages - 1;
}

function render() {
  const list = filtered();
  document.getElementById('count').textContent = `${fmt.int(list.length)} pairs shown`;
  drawCharts(list);
  drawTable(list);
}

document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => {
  state.view = b.dataset.view; state.page = 0;
  document.querySelectorAll('.seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  render();
}));
document.getElementById('f-country').addEventListener('change', (e) => { state.country = e.target.value; state.page = 0; render(); });
document.getElementById('f-cpv').addEventListener('change', (e) => { state.cpv = e.target.value; state.page = 0; render(); });
document.getElementById('f-q').addEventListener('input', (e) => { state.q = e.target.value; state.page = 0; render(); });
document.getElementById('f-ch').addEventListener('change', (e) => { state.ch = e.target.checked; state.page = 0; render(); });
document.getElementById('prev').addEventListener('click', () => { state.page--; render(); });
document.getElementById('next').addEventListener('click', () => { state.page++; render(); });
document.querySelectorAll('#tbl th').forEach((th) => {
  const go = () => { const k = th.dataset.k;
    if (state.sort === k) state.dir = -state.dir; else { state.sort = k; state.dir = ['p12', 'p6', 'pk', 'sb'].includes(k) ? -1 : 1; }
    state.page = 0; render(); };
  th.addEventListener('click', go);
  th.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
});
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => drawCharts(filtered()), 120); });
render();
</script>
</body>
</html>
"""


    keys, rows = build_rows()
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("__KEYS__", dump(keys)).replace("__ROWS__", dump(rows))
            .replace("__SUMMARY__", dump(summary())))
    OUT.write_text(html, encoding="utf-8")
    print(OUT, f"{len(rows)} rows, {len(html) / 1e6:.2f} MB")


# ----------------------------------------------------------------------------------------------------
# quiet_pairs_page  (was code/15_build_quiet_pairs_page.py)
# ----------------------------------------------------------------------------------------------------
def quiet_pairs_page():
    """Step 15: list every quiet pair for 2027 and build a page to explore them (first_iteration/quiet_pairs_2027.html).

A quiet pair is a buyer x CPV group with no medtech call in the 12 months before the 1 Dec 2026 cutoff.
For each one: the 2027 chance of a call (step 9's model), whether the whole buyer is silent in medtech or
still buys in other groups, the buyer type, how long the pair has been silent, its call history, and the
institution signals from steps 10-12 (health building works, equipment maintenance, hospital IT, EU funds).
UK buyers are left out in step 7 (they left TED at Brexit).
Outputs: results/buyer_level/quiet_pairs_2027.csv and quiet_pairs_2027.html (self-contained, works offline).

    Former code/15_build_quiet_pairs_page.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = ROOT / "results" / "buyer_level"


    def build():
        f = pd.read_csv(RES / "feed_2027_all_pairs.csv")
        f = f[f.quiet_pair].copy()
        f["cpv4"] = f.cpv_group.str[:4]
        p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
        p = p[p.cutoff == "2026-12-01"][["pair", "buyer_name", "country", "cpv4", "A_months_since_call", "A_calls_all",
                                         "A_months_since_any", "A_buyer_calls_12m", "Bd_months_since_pin"]]
        i = pd.read_parquet(ROOT / "data" / "panel_institution.parquet")
        i = i[i.cutoff == "2026-12-01"].drop(columns=["buyer", "cutoff"])
        q = f.merge(p, on=["buyer_name", "country", "cpv4"], how="left").merge(i, on="pair", how="left")
        q["buyer_state"] = np.where(q.A_buyer_calls_12m > 0, "Active in other groups", "Silent in all medtech")
        TYPE = {"other": "Other or unknown", "hospital": "Hospital", "university hospital": "University hospital",
                "central purchasing": "Central purchasing", "regional health authority": "Regional health authority",
                "municipality": "Municipality", "university or research": "University or research",
                "defence or ministry": "Defence or ministry"}
        q["buyer_type"] = q.I_type.map(TYPE).fillna("Other or unknown")

        def inst(r):
            out = []
            if r.I_build_calls + r.I_build_awards > 0:
                out.append(f"health building works in 3 y ({int(r.I_build_calls)} calls, {int(r.I_build_awards)} awards)")
            if r.I_maint_ends_next12 > 0:
                out.append("equipment maintenance contract ends within 12 months")
            if r.I_maint_calls + r.I_maint_awards > 0:
                out.append(f"equipment maintenance tendered in 2 y ({int(r.I_maint_calls + r.I_maint_awards)})")
            if r.I_it_calls + r.I_it_awards > 0:
                out.append(f"hospital IT tendered in 2 y ({int(r.I_it_calls + r.I_it_awards)})")
            if r.I_eu_funds > 0:
                out.append("EU-funded building, maintenance or IT notice")
            return "; ".join(out)
        q["institution_signals"] = q.apply(inst, axis=1)
        q = q.sort_values("p_call_12m", ascending=False).reset_index(drop=True)
        cols = ["buyer_name", "country", "nuts2", "cpv_group", "buyer_type", "buyer_state", "p_call_12m", "p_call_6m",
                "A_months_since_call", "A_calls_all", "A_months_since_any", "A_buyer_calls_12m", "institution_signals",
                "expected_window", "evidence", "stage", "incumbent", "p_incumbent_keeps", "single_bid_rate",
                "buyer_in_challenge_data"]
        out = q[cols].rename(columns={"A_months_since_call": "months_since_pair_call", "A_calls_all": "pair_calls_history",
                                      "A_months_since_any": "months_since_pair_notice",
                                      "A_buyer_calls_12m": "buyer_calls_other_groups_12m"})
        out.to_csv(RES / "quiet_pairs_2027.csv", index=False)
        return out


    def page_data(q):
        r3 = lambda s: s.round(3).where(s.notna(), None)
        r0 = lambda s: s.round(0).where(s.notna(), None)
        cols = {"b": q.buyer_name, "c": q.country, "n": q.nuts2.fillna(""), "g": q.cpv_group.str.strip(),
                "t": q.buyer_type, "st": q.buyer_state, "p12": r3(q.p_call_12m), "p6": r3(q.p_call_6m),
                "lc": r0(q.months_since_pair_call), "hc": q.pair_calls_history.astype(int), "la": r0(q.months_since_pair_notice),
                "ins": q.institution_signals.fillna(""), "w": q.expected_window, "ev": q.evidence.fillna(""),
                "inc": q.incumbent.fillna(""), "pk": r3(q.p_incumbent_keeps), "sb": r3(q.single_bid_rate),
                "ch": q.buyer_in_challenge_data.astype(int)}
        keys = list(cols)
        rows = [[None if (isinstance(v, float) and np.isnan(v)) else (int(v) if isinstance(v, (np.integer,)) else v)
                 for v in rec] for rec in zip(*[cols[k] for k in keys])]
        prof = pd.read_csv(ROOT / "results" / "quiet_pairs" / "profile_buyer_state.csv", index_col=0)
        hist = {"silent": float(prof.loc["buyer quiet in all medtech", "base_rate"]),
                "active": float(prof.loc["buyer active in other groups", "base_rate"])}
        return keys, rows, hist


    TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quiet Pairs 2027</title>
<style>
/* Layout: the finding, figures, filter bar, four linked charts, then the full list. */
:root{
  --bg:#f6f7f8;--panel:#ffffff;--fg:#17202a;--muted:#5d6b78;--line:#dde3e8;
  --accent:#0b6e75;--accent-soft:#d7eeef;--warm:#b4561f;--warm-soft:#f7e3d6;
  --font:"Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif;--display:"Space Grotesk","Inter","Segoe UI",sans-serif;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#11171c;--panel:#182129;--fg:#e3e9ee;--muted:#98a6b2;--line:#2a3640;
  --accent:#4fc0c7;--accent-soft:#173539;--warm:#ee9a62;--warm-soft:#3b2717;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 var(--font);
  padding:32px max(16px,env(safe-area-inset-right)) 64px max(16px,env(safe-area-inset-left))}
.wrap{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:28px}
h1,h2{font-family:var(--display);margin:0;text-wrap:balance;letter-spacing:-.01em}
h1{font-size:clamp(26px,4vw,36px);font-weight:700}
h2{font-size:17px;font-weight:600}
p{margin:0;max-width:80ch}
a{color:var(--accent)}
.eyebrow{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.muted{color:var(--muted);font-size:13px}
b{font-variant-numeric:tabular-nums}
header{display:flex;flex-direction:column;gap:10px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:2px;min-width:0}
.kpi .v{font-family:var(--display);font-size:28px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .l{font-size:12.5px;color:var(--muted)}
.filters{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);
  display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--panel)}
.seg button{border:0;background:transparent;color:var(--fg);font:inherit;font-size:13px;padding:7px 12px;cursor:pointer}
.seg button+button{border-left:1px solid var(--line)}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--panel)}
select,input[type=search]{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px;min-width:0}
input[type=search]{flex:1 1 200px}
label.chk{font-size:13px;display:inline-flex;gap:6px;align-items:center;color:var(--muted)}
button:focus-visible,select:focus-visible,input:focus-visible,th:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.count{margin-left:auto;font-size:13px;color:var(--muted)}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:16px}
.chart{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:8px;min-width:0;position:relative}
.chart svg{display:block;width:100%}
.chart text{font:12px var(--font);fill:var(--fg)}
.chart .bar{fill:var(--accent)}
.chart .bar.silent{fill:var(--warm)}
.chart .bar.sel{opacity:.7}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);box-shadow:0 4px 14px rgba(0,0,0,.15);
  border-radius:6px;padding:6px 9px;font-size:12px;max-width:260px;z-index:3}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;font-weight:600;color:var(--muted);white-space:nowrap;cursor:pointer;user-select:none;background:var(--panel)}
th[aria-sort="descending"]::after{content:" ↓"}th[aria-sort="ascending"]::after{content:" ↑"}
td.num,th.num{text-align:right;white-space:nowrap}
td.buyer{min-width:200px}td.wide{min-width:240px;color:var(--muted)}td.g{min-width:140px}
tbody tr:hover{background:var(--accent-soft)}
.pill{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:999px;white-space:nowrap}
.pill.silent{background:var(--warm-soft)}.pill.active{background:var(--accent-soft)}
.meter{display:inline-block;width:46px;height:6px;border-radius:3px;background:var(--line);vertical-align:middle;margin-left:6px;overflow:hidden}
.meter i{display:block;height:100%;background:var(--accent)}
.pager{display:flex;gap:8px;align-items:center;justify-content:flex-end;font-size:13px;color:var(--muted)}
.pager button{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
.pager button:disabled{opacity:.4;cursor:default}
details{border-top:1px solid var(--line);padding-top:14px;font-size:13.5px;color:var(--muted)}
summary{cursor:pointer;color:var(--fg);font-weight:600}
dl{display:grid;grid-template-columns:minmax(0,max-content) minmax(0,1fr);gap:8px 18px;margin:12px 0 0}
dt{color:var(--fg)}dd{margin:0}
@media (max-width:560px){dl{grid-template-columns:minmax(0,1fr)}.count{margin-left:0}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <span class="eyebrow">PromptHack 05 · Medtech, Europe · cutoff 1 Dec 2026 · <a href="feed_2027.html">2027 feed</a></span>
  <h1>Quiet Pairs 2027</h1>
  <p>Every buyer and medtech category with no call for tender in the last 12 months, ranked by the chance of a call in 2027. Most stay quiet: historically <b id="h-active"></b> of pairs whose buyer still buys in other groups called within a year, and only <b id="h-silent"></b> of pairs whose buyer was silent in all of medtech. Institution signals show what else the buyer has tendered: building works, equipment maintenance or hospital IT.</p>
</header>

<section class="kpis" aria-label="Headline figures">
  <div class="kpi"><span class="v" id="k-all"></span><span class="l">Quiet pairs</span></div>
  <div class="kpi"><span class="v" id="k-silent"></span><span class="l">Buyer silent in all medtech</span></div>
  <div class="kpi"><span class="v" id="k-30"></span><span class="l">Chance of a call 0.3 or more</span></div>
  <div class="kpi"><span class="v" id="k-ins"></span><span class="l">With an institution signal</span></div>
  <div class="kpi"><span class="v" id="k-never"></span><span class="l">Pair never had a call (awards or PINs only)</span></div>
</section>

<div class="filters" role="search">
  <div class="seg" role="group" aria-label="Buyer state">
    <button type="button" data-st="" aria-pressed="true">All</button>
    <button type="button" data-st="Silent in all medtech" aria-pressed="false">Silent buyers</button>
    <button type="button" data-st="Active in other groups" aria-pressed="false">Active in other groups</button>
  </div>
  <select id="f-band" aria-label="Chance of a call">
    <option value="">Any chance</option><option value="0.5">0.5 or more</option><option value="0.3">0.3 or more</option>
    <option value="0.2">0.2 or more</option><option value="0.1">0.1 or more</option>
  </select>
  <select id="f-type" aria-label="Buyer type"><option value="">All buyer types</option></select>
  <select id="f-country" aria-label="Country"><option value="">All countries</option></select>
  <select id="f-cpv" aria-label="CPV group"><option value="">All CPV groups</option></select>
  <input type="search" id="f-q" placeholder="Search buyer" aria-label="Search buyer">
  <label class="chk"><input type="checkbox" id="f-ins"> Has institution signal</label>
  <label class="chk"><input type="checkbox" id="f-ch"> In challenge data</label>
  <span class="count" id="count" aria-live="polite"></span>
</div>

<div class="legend"><span><i class="sw" style="background:var(--accent)"></i>Buyer active in other groups</span><span><i class="sw" style="background:var(--warm)"></i>Buyer silent in all medtech</span></div>
<section class="charts">
  <div class="chart" id="ch-band"><h2>Chance of a call in 2027</h2><p class="muted">Click a bar to keep pairs at or above it.</p><div class="plot"></div></div>
  <div class="chart" id="ch-type"><h2>By buyer type</h2><p class="muted">Read from the buyer's name. Click to filter.</p><div class="plot"></div></div>
  <div class="chart" id="ch-country"><h2>By country</h2><p class="muted">Top 12. Click to filter.</p><div class="plot"></div></div>
  <div class="chart" id="ch-silence"><h2>How long the pair has been silent</h2><p class="muted">Months since its last medtech notice of any kind.</p><div class="plot"></div></div>
</section>

<section>
  <div class="tablewrap">
    <table id="tbl">
      <thead><tr>
        <th data-k="b" tabindex="0">Buyer</th>
        <th data-k="c" tabindex="0">Country</th>
        <th data-k="g" tabindex="0">CPV group</th>
        <th data-k="t" tabindex="0">Buyer type</th>
        <th data-k="st" tabindex="0">Buyer state</th>
        <th class="num" data-k="p12" tabindex="0">Chance 12 mo</th>
        <th class="num" data-k="lc" tabindex="0">Last call, months ago</th>
        <th class="num" data-k="hc" tabindex="0">Calls in history</th>
        <th data-k="ins" tabindex="0">Institution signals</th>
        <th data-k="w" tabindex="0">Expected window</th>
        <th data-k="inc" tabindex="0">Incumbent</th>
        <th class="num" data-k="sb" tabindex="0">Single-bid rate</th>
        <th data-k="ev" tabindex="0">Evidence</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>
  <div class="pager"><button type="button" id="prev">Previous</button><span id="page"></span><button type="button" id="next">Next</button></div>
</section>

<details>
  <summary>How to read this page</summary>
  <dl>
    <dt>Quiet pair</dt><dd>One public buyer and one 4-digit medtech CPV group with no call for tender in the 12 months before 1 December 2026. The list covers pairs with any notice in the last 6 years.</dd>
    <dt>Buyer state</dt><dd>Silent in all medtech: the buyer had no medtech call in any group for a year. Active in other groups: it still buys other medtech. Silent buyers are the hard cases: the model ranks them at an average precision of about 0.13.</dd>
    <dt>Chance 12 mo</dt><dd>The step 9 model's probability of a call within 12 months. 0.3 or more counts as an early warning in the 2027 feed.</dd>
    <dt>Institution signals</dt><dd>What the same buyer tendered on TED outside medtech: health building works (3 years), medical equipment maintenance (2 years), maintenance contracts ending within 12 months, hospital IT (2 years), EU-funded notices. In 2025 quiet pairs with one of these called about twice as often, but they add only a little on top of the model.</dd>
    <dt>Buyer type</dt><dd>Read from the buyer's name with keywords in several languages, so many stay "Other or unknown".</dd>
    <dt>Source</dt><dd>first_iteration/results/buyer_level/quiet_pairs_2027.csv, built by code/15_build_quiet_pairs_page.py. No contact details are used.</dd>
  </dl>
</details>
</div>

<script>
const K = __KEYS__;
const RAW = __ROWS__;
const H = __HIST__;
const rows = RAW.map((r) => { const o = {}; K.forEach((k, j) => o[k] = r[j]); return o; });
const fmt = {int: (v) => v.toLocaleString('en-US'), pct: (v) => Math.round(v * 100) + '%', dec: (v) => v == null ? '—' : v.toFixed(2)};
const state = {st: '', band: 0, type: '', country: '', cpv: '', q: '', ins: false, ch: false, sort: 'p12', dir: -1, page: 0};
const PAGE = 50;
const set = (id, t) => { document.getElementById(id).textContent = t; };
set('h-active', fmt.pct(H.active)); set('h-silent', fmt.pct(H.silent));
set('k-all', fmt.int(rows.length));
set('k-silent', fmt.int(rows.filter((r) => r.st === 'Silent in all medtech').length));
set('k-30', fmt.int(rows.filter((r) => r.p12 >= 0.3).length));
set('k-ins', fmt.int(rows.filter((r) => r.ins).length));
set('k-never', fmt.int(rows.filter((r) => r.hc === 0).length));
const fill = (id, vals) => { const s = document.getElementById(id); vals.forEach((v) => s.append(new Option(v, v))); };
fill('f-type', [...new Set(rows.map((r) => r.t))].sort());
fill('f-country', [...new Set(rows.map((r) => r.c))].sort());
fill('f-cpv', [...new Set(rows.map((r) => r.g))].sort());

function filtered() {
  const q = state.q.trim().toLowerCase();
  return rows.filter((r) => (!state.st || r.st === state.st) && (r.p12 >= state.band) && (!state.type || r.t === state.type) &&
    (!state.country || r.c === state.country) && (!state.cpv || r.g === state.cpv) && (!state.ins || r.ins) &&
    (!state.ch || r.ch === 1) && (!q || r.b.toLowerCase().includes(q)));
}

const NS = 'http://www.w3.org/2000/svg';
function el(tag, a, p) { const e = document.createElementNS(NS, tag); Object.entries(a).forEach(([k, v]) => e.setAttribute(k, v)); if (p) p.append(e); return e; }
function tip(box, ev, text) {
  let t = box.querySelector('.tip'); if (!t) { t = document.createElement('div'); t.className = 'tip'; box.append(t); }
  if (!ev) { t.hidden = true; return; }
  const r = box.getBoundingClientRect(); t.textContent = text; t.hidden = false;
  t.style.left = Math.min(ev.clientX - r.left + 12, r.width - t.offsetWidth - 4) + 'px'; t.style.top = (ev.clientY - r.top + 14) + 'px';
}
function group(list, keyFn) {
  const m = new Map();
  list.forEach((r) => { const k = keyFn(r); if (k == null) return; const g = m.get(k) || {key: k, active: 0, silent: 0, total: 0};
    r.st === 'Silent in all medtech' ? g.silent++ : g.active++; g.total++; m.set(k, g); });
  return [...m.values()];
}
function hbars(id, groups, label, selected, onPick) {
  const box = document.getElementById(id), plot = box.querySelector('.plot');
  const W = Math.max(260, plot.clientWidth), valW = 58, barH = 10, rowH = 30, max = Math.max(1, ...groups.map((g) => g.total));
  const svg = el('svg', {viewBox: `0 0 ${W} ${groups.length * rowH + 4}`, height: groups.length * rowH + 4, role: 'img', 'aria-label': box.querySelector('h2').textContent});
  groups.forEach((g, i) => {
    const y = i * rowH, sx = (W - valW) / max, wa = g.active * sx, ws = g.silent * sx, sel = g.key === selected ? ' sel' : '';
    el('text', {x: 0, y: y + 11}, svg).textContent = label(g.key);
    el('rect', {x: 0, y: y + 16, width: g.active ? Math.max(1, wa) : 0, height: barH, rx: 2, class: 'bar' + sel}, svg);
    el('rect', {x: wa, y: y + 16, width: g.silent ? Math.max(1, ws) : 0, height: barH, rx: 2, class: 'bar silent' + sel}, svg);
    el('text', {x: W, y: y + 25, 'text-anchor': 'end'}, svg).textContent = fmt.int(g.total);
    const hit = el('rect', {x: 0, y: y + 2, width: W, height: rowH - 2, fill: 'transparent', style: onPick ? 'cursor:pointer' : ''}, svg);
    hit.addEventListener('pointermove', (ev) => tip(box, ev, `${label(g.key)}: ${fmt.int(g.total)} pairs (${fmt.int(g.silent)} with a silent buyer)`));
    hit.addEventListener('pointerleave', () => tip(box, null));
    if (onPick) hit.addEventListener('click', () => onPick(g.key));
  });
  plot.replaceChildren(svg);
}
const BANDS = [[0.5, '0.5 or more'], [0.3, '0.3 to 0.5'], [0.2, '0.2 to 0.3'], [0.1, '0.1 to 0.2'], [0, 'Under 0.1']];
const bandOf = (p) => BANDS.find(([lo]) => p >= lo)[0];
const SIL = [[12, 'Under 1 year'], [24, '1 to 2 years'], [48, '2 to 4 years'], [1e9, '4 to 6 years']];
function drawCharts(list) {
  hbars('ch-band', group(list, (r) => bandOf(r.p12)).sort((a, b) => b.key - a.key), (k) => BANDS.find((b) => b[0] === k)[1], state.band || null,
    (k) => { state.band = state.band === k ? 0 : k; document.getElementById('f-band').value = state.band ? String(state.band) : ''; state.page = 0; render(); });
  hbars('ch-type', group(list, (r) => r.t).sort((a, b) => b.total - a.total), (k) => k, state.type,
    (k) => { state.type = state.type === k ? '' : k; document.getElementById('f-type').value = state.type; state.page = 0; render(); });
  hbars('ch-country', group(list, (r) => r.c).sort((a, b) => b.total - a.total).slice(0, 12), (k) => k, state.country,
    (k) => { state.country = state.country === k ? '' : k; document.getElementById('f-country').value = state.country; state.page = 0; render(); });
  hbars('ch-silence', group(list, (r) => r.la == null ? null : SIL.findIndex(([hi]) => r.la < hi)).sort((a, b) => a.key - b.key), (k) => SIL[k][1], null, null);
}
function td(tr, text, cls) { const c = document.createElement('td'); c.textContent = text; if (cls) c.className = cls; tr.append(c); return c; }
function drawTable(list) {
  const k = state.sort, d = state.dir;
  const s = [...list].sort((a, b) => { const x = a[k], y = b[k];
    if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
    return (typeof x === 'number' ? x - y : String(x).localeCompare(String(y))) * d; });
  const pages = Math.max(1, Math.ceil(s.length / PAGE)); state.page = Math.min(state.page, pages - 1);
  document.querySelector('#tbl tbody').replaceChildren(...s.slice(state.page * PAGE, state.page * PAGE + PAGE).map((r) => {
    const tr = document.createElement('tr');
    td(tr, r.b, 'buyer'); td(tr, r.c); td(tr, r.g, 'g'); td(tr, r.t);
    const sc = td(tr, ''); const pill = document.createElement('span');
    pill.className = 'pill ' + (r.st === 'Silent in all medtech' ? 'silent' : 'active'); pill.textContent = r.st; sc.append(pill);
    const p = td(tr, fmt.dec(r.p12), 'num'); const m = document.createElement('span'); m.className = 'meter';
    const f = document.createElement('i'); f.style.width = Math.round(r.p12 * 100) + '%'; m.append(f); p.append(m);
    td(tr, r.lc == null ? 'never' : fmt.int(r.lc), 'num'); td(tr, fmt.int(r.hc), 'num');
    td(tr, r.ins || '—', 'wide'); td(tr, r.w); td(tr, r.inc || '—'); td(tr, r.sb == null ? '—' : fmt.pct(r.sb), 'num'); td(tr, r.ev || '—', 'wide');
    return tr; }));
  document.querySelectorAll('#tbl th').forEach((th) => th.setAttribute('aria-sort', th.dataset.k === k ? (d > 0 ? 'ascending' : 'descending') : 'none'));
  set('page', `Page ${state.page + 1} of ${pages}`);
  document.getElementById('prev').disabled = state.page === 0; document.getElementById('next').disabled = state.page >= pages - 1;
}
function render() { const list = filtered(); set('count', `${fmt.int(list.length)} quiet pairs shown`); drawCharts(list); drawTable(list); }

document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => {
  state.st = b.dataset.st; state.page = 0;
  document.querySelectorAll('.seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); render(); }));
const on = (id, ev, fn) => document.getElementById(id).addEventListener(ev, (e) => { fn(e.target); state.page = 0; render(); });
on('f-band', 'change', (t) => { state.band = t.value ? +t.value : 0; });
on('f-type', 'change', (t) => { state.type = t.value; });
on('f-country', 'change', (t) => { state.country = t.value; });
on('f-cpv', 'change', (t) => { state.cpv = t.value; });
on('f-q', 'input', (t) => { state.q = t.value; });
on('f-ins', 'change', (t) => { state.ins = t.checked; });
on('f-ch', 'change', (t) => { state.ch = t.checked; });
document.getElementById('prev').addEventListener('click', () => { state.page--; render(); });
document.getElementById('next').addEventListener('click', () => { state.page++; render(); });
document.querySelectorAll('#tbl th').forEach((th) => {
  const go = () => { const k = th.dataset.k; if (state.sort === k) state.dir = -state.dir;
    else { state.sort = k; state.dir = ['p12', 'sb', 'hc'].includes(k) ? -1 : 1; } state.page = 0; render(); };
  th.addEventListener('click', go);
  th.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
});
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => drawCharts(filtered()), 120); });
render();
</script>
</body>
</html>
"""


    q = build()
    keys, rows, hist = page_data(q)
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__KEYS__", dump(keys)).replace("__ROWS__", dump(rows)).replace("__HIST__", dump(hist))
    out = ROOT / "quiet_pairs_2027.html"
    out.write_text(html, encoding="utf-8")
    print(out, f"{len(rows)} quiet pairs, {len(html) / 1e6:.2f} MB")
    print(q.buyer_state.value_counts().to_dict(), (q.institution_signals != "").sum())


# ----------------------------------------------------------------------------------------------------
# step3_page  (was code/24_build_step3_page.py)
# ----------------------------------------------------------------------------------------------------
def step3_page():
    """Step 24: build a standalone HTML page for whiteboard step 3 (first_iteration/step3_2027.html).

Reads results/step3/ (step 23): the 2027 labels, the top likely suppliers per pair and the summary with the
filter backtest and link-model tests. Writes one self-contained file: data, styles and scripts inline, no
library, works offline. Same look as the feed page (step 14). Rerun after step 23 to refresh it.

    Former code/24_build_step3_page.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = ROOT / "results" / "step3"
    OUT = ROOT / "step3_2027.html"
    TOP = 5


    def short(s, n=70):
        if not isinstance(s, str):
            return ""
        s = s.split(";")[0].strip()
        return s if len(s) <= n else s[:n - 1].rstrip() + "…"


    def build_rows():
        f = pd.read_csv(RES / "step3_tenders_2027.csv")
        f = f[(f.stage != "below threshold") | f.early_warning].reset_index(drop=True)
        l = pd.read_csv(RES / "step3_likely_suppliers_2027.csv")
        l = l[l["rank"] <= TOP].sort_values(["buyer_name", "country", "cpv_group", "rank"])
        r = lambda x, k=3: None if pd.isna(x) else round(float(x), k)
        tops = {k: [[g.supplier_name.iloc[i] if isinstance(g.supplier_name.iloc[i], str) else "",
                     r(g.p_win.iloc[i]), int(g.wins_in_pair.iloc[i]), int(g.wins_at_buyer.iloc[i]),
                     r(g.market_share_country_group.iloc[i])] for i in range(len(g))]
                for k, g in l.groupby(["buyer_name", "country", "cpv_group"])}
        rows = []
        for x in f.itertuples(index=False):
            rows.append({"b": x.buyer_name, "c": x.country, "g": str(x.cpv_group).strip(), "p12": r(x.p_call_12m),
                         "p6": r(x.p_call_6m), "w": x.expected_window if isinstance(x.expected_window, str) else "",
                         "ev": x.evidence if isinstance(x.evidence, str) else "", "s": x.stage, "e": int(bool(x.early_warning)),
                         "inc": x.incumbent_step3 if isinstance(x.incumbent_step3, str) else "",
                         "pk": r(x.p_incumbent_keeps_step3), "iw": None if pd.isna(x.incumbent_pair_wins) else int(x.incumbent_pair_wins),
                         "im": r(x.incumbent_months_since_win, 0), "nc": int(x.n_candidate_suppliers),
                         "cf": short(x.flag_central_framework), "da": int(bool(x.flag_direct_award_route)),
                         "nat": x.flag_national_call_last_3m if isinstance(x.flag_national_call_last_3m, str) else "",
                         "o": r(x.opportunity_score), "ch": int(bool(x.buyer_in_challenge_data)),
                         "t": tops.get((x.buyer_name, x.country, x.cpv_group), [])})
        keys = list(rows[0])
        return keys, [[row[k] for k in keys] for row in rows]


    def summary():
        s = json.loads((RES / "step3_summary.json").read_text())
        pick = lambda m: {k: m[k] for k in ("awards", "candidate_recall", "hit1_in_candidates", "hit5_in_candidates")}
        out = {"feed": s["feed_2027"], "graph": s["graph"], "filters": s["filter_backtest_2025"]}
        for name, key in (("main", "link_model_main_split"), ("early", "link_model_early_split")):
            m = s[key]
            out[name] = {"model": pick(m["model"]), "history": pick(m["baseline_history"]),
                         "market": pick(m["baseline_market_share"]), "inc": m["incumbent"]}
        return out


    TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tender Foresight 2027 · Step 3: filter, match, label incumbents</title>
<style>
/* Layout: header with the finding, the step drawn as a line with its counts, the evidence, then the table. */
:root{
  --bg:#f6f7f8;--panel:#ffffff;--fg:#17202a;--muted:#5d6b78;--line:#dde3e8;
  --accent:#0b6e75;--accent-soft:#d7eeef;--warm:#b4561f;--warm-soft:#f7e3d6;--grey:#9aa6b0;
  --font:"Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif;--display:"Space Grotesk","Inter","Segoe UI",sans-serif;
  color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#11171c;--panel:#182129;--fg:#e3e9ee;--muted:#98a6b2;--line:#2a3640;
  --accent:#4fc0c7;--accent-soft:#173539;--warm:#ee9a62;--warm-soft:#3b2717;--grey:#5f6d78;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 var(--font);
  padding:32px max(16px,env(safe-area-inset-right)) 64px max(16px,env(safe-area-inset-left))}
.wrap{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:28px}
h1,h2,h3{font-family:var(--display);margin:0;text-wrap:balance;letter-spacing:-.01em}
h1{font-size:clamp(26px,4vw,36px);font-weight:700}
h2{font-size:19px;font-weight:600}
h3{font-size:15px;font-weight:600}
p{margin:0;max-width:78ch}
a{color:var(--accent)}
.eyebrow{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.muted{color:var(--muted);font-size:13px}
b,.num{font-variant-numeric:tabular-nums}
header,section{display:flex;flex-direction:column;gap:12px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:2px;min-width:0}
.kpi .v{font-family:var(--display);font-size:28px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .l{font-size:12.5px;color:var(--muted)}

/* the step as a line: scored -> cut -> probable -> diamond -> two lanes */
.flow{display:grid;grid-template-columns:minmax(0,1fr) 28px minmax(0,1fr) 28px minmax(0,1fr) 28px minmax(0,1.15fr);align-items:center;gap:0}
.node{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;display:flex;flex-direction:column;gap:2px;min-width:0}
.node .v{font-family:var(--display);font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.node .l{font-size:12.5px;color:var(--muted)}
.node.drop{border-style:dashed}
.node.q{border-radius:8px;border-color:var(--fg)}
.arrow{text-align:center;color:var(--grey);font-size:18px}
.lanes{display:flex;flex-direction:column;gap:8px;min-width:0}
.lane{border-radius:8px;padding:10px 14px;display:flex;flex-direction:column;gap:1px}
.lane.out{background:var(--accent-soft)}
.lane.inc{border:1px solid var(--line);background:var(--panel)}
.lane .k{font-size:12px;font-weight:600;color:var(--muted)}
.lane .v{font-family:var(--display);font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.flags{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:baseline;font-size:13px;color:var(--muted);
  border-top:1px solid var(--line);padding-top:10px}
.flags b{color:var(--fg)}
@media (max-width:860px){.flow{grid-template-columns:minmax(0,1fr)}.arrow{transform:rotate(90deg);height:24px}}

.ev{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:10px;min-width:0;position:relative}
.card svg{display:block;width:100%}
.card text{font:12px var(--font);fill:var(--muted)}
.card text.lab{fill:var(--fg)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.mini{border-collapse:collapse;width:100%;font-size:13px}
.mini th,.mini td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
.mini th{font-size:12px;font-weight:600;color:var(--muted)}
.mini td.num,.mini th.num{text-align:right}
.verdict{font-size:12px;color:var(--muted)}

.filters{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);
  display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--panel)}
.seg button{border:0;background:transparent;color:var(--fg);font:inherit;font-size:13px;padding:7px 12px;cursor:pointer}
.seg button+button{border-left:1px solid var(--line)}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--panel)}
select,input[type=search]{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px;min-width:0}
input[type=search]{flex:1 1 200px}
button:focus-visible,select:focus-visible,input:focus-visible,th:focus-visible,tr:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.count{margin-left:auto;font-size:13px;color:var(--muted)}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px}
table.main{border-collapse:collapse;width:100%;font-size:13px}
.main th,.main td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
.main th{font-size:12px;font-weight:600;color:var(--muted);white-space:nowrap;cursor:pointer;user-select:none;background:var(--panel)}
.main th[aria-sort="descending"]::after{content:" ↓"}.main th[aria-sort="ascending"]::after{content:" ↑"}
.main td.num,.main th.num{text-align:right;white-space:nowrap}
td.buyer{min-width:190px}td.g{min-width:130px}td.sup{min-width:240px;color:var(--muted)}
tbody tr.r{cursor:pointer}
tbody tr.r:hover{background:var(--accent-soft)}
tbody tr.open{background:var(--accent-soft)}
tr.detail td{background:var(--bg);padding:12px 14px 16px}
.detail-grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:18px;position:sticky;left:14px;
  width:min(1120px,calc(100vw - 72px))}  /* stays in view while the wide table scrolls sideways */
@media (max-width:760px){.detail-grid{grid-template-columns:minmax(0,1fr)}}
.detail dl{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:4px 14px;margin:0;font-size:12.5px}
.detail dt{color:var(--muted)}.detail dd{margin:0}
.pill{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:999px;white-space:nowrap;border:1px solid var(--line)}
.pill.outstanding{background:var(--accent-soft);border-color:transparent}
.pill.incumbent{background:transparent;color:var(--muted)}
.pill.early{background:var(--warm-soft);border-color:transparent}
.chip{display:inline-block;font-size:11px;padding:0 6px;border-radius:4px;border:1px solid var(--line);color:var(--muted);margin:0 4px 2px 0;white-space:nowrap}
.meter{display:inline-block;width:46px;height:6px;border-radius:3px;background:var(--line);vertical-align:middle;margin-left:6px;overflow:hidden}
.meter i{display:block;height:100%;background:var(--accent)}
.pager{display:flex;gap:8px;align-items:center;justify-content:flex-end;font-size:13px;color:var(--muted)}
.pager button{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
.pager button:disabled{opacity:.4;cursor:default}
details{border-top:1px solid var(--line);padding-top:14px;font-size:13.5px;color:var(--muted)}
summary{cursor:pointer;color:var(--fg);font-weight:600}
details dl{display:grid;grid-template-columns:minmax(0,max-content) minmax(0,1fr);gap:8px 18px;margin:12px 0 0}
details dt{color:var(--fg)}details dd{margin:0}
@media (max-width:560px){details dl{grid-template-columns:minmax(0,1fr)}.count{margin-left:0}}
@media (prefers-reduced-motion:no-preference){.seg button,tbody tr{transition:background .12s}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <span class="eyebrow">PromptHack 05 · Tender Foresight Pipeline · step 3 of 6 · cutoff 1 Dec 2026 · <a href="feed_2027.html">2027 feed</a> · <a href="quiet_pairs_2027.html">quiet pairs</a></span>
  <h1>Step 3: filter, match, label incumbents</h1>
  <p>Step 2 gives each public buyer and medtech category a chance of a call in 2027. This step keeps the probable ones, ranks the suppliers each buyer is likely to buy from, and asks the whiteboard's question: will the current supplier win again? Where it probably won't, the call is <b>outstanding</b> and goes on to supplier matching (step 4).</p>
</header>

<section class="kpis" aria-label="Headline figures">
  <div class="kpi"><span class="v" id="k-out"></span><span class="l">Outstanding: passed to step 4</span></div>
  <div class="kpi"><span class="v" id="k-inc"></span><span class="l">Incumbent renewals: reported only</span></div>
  <div class="kpi"><span class="v" id="k-early"></span><span class="l">Early warnings: quiet for a year, chance ≥ 0.3</span></div>
  <div class="kpi"><span class="v" id="k-top5"></span><span class="l">Backtest: real winner in the top 5, when among the candidates</span></div>
  <div class="kpi"><span class="v" id="k-auc"></span><span class="l">Backtest AUC: does the current supplier win again?</span></div>
</section>

<section aria-labelledby="h-flow">
  <h2 id="h-flow">The step, with its 2027 counts</h2>
  <div class="flow">
    <div class="node"><span class="v" id="f-in"></span><span class="l">pairs from step 2 with a 12-month chance ≥ 0.3</span></div>
    <div class="arrow" aria-hidden="true">→</div>
    <div class="node drop"><span class="v" id="f-drop"></span><span class="l">below 0.5: dropped, but <b id="f-drop-ew"></b> stay listed as early warnings</span></div>
    <div class="arrow" aria-hidden="true">→</div>
    <div class="node q"><span class="v" id="f-prob"></span><span class="l">probable calls. Will the current supplier win again (p ≥ 0.5)?</span></div>
    <div class="arrow" aria-hidden="true">→</div>
    <div class="lanes">
      <div class="lane inc"><span class="k">Yes · incumbent renewal</span><span class="v" id="f-inc"></span><span class="muted">Reported, not passed on</span></div>
      <div class="lane out"><span class="k">No · outstanding</span><span class="v" id="f-out"></span><span class="muted">To step 4, with the ranked likely suppliers</span></div>
    </div>
  </div>
  <div class="flags"><span>Flagged, not dropped, among probable calls:</span>
    <span><b id="fl-cf"></b> central framework in the category</span>
    <span><b id="fl-da"></b> last bought by direct award</span>
    <span><b id="fl-nat"></b> call on a national portal in the last 3 months</span></div>
</section>

<section aria-labelledby="h-ev">
  <h2 id="h-ev">Why the step looks like this</h2>
  <div class="ev">
    <div class="card">
      <h3>The board's filters, tested before use</h3>
      <p class="muted">Probable pairs in the 2025 test quarters: how often flagged pairs published a call within 12 months, against the rest.</p>
      <table class="mini" id="t-filters">
        <thead><tr><th>Filter</th><th class="num">Flagged</th><th class="num">Call rate, flagged</th><th class="num">Rest</th></tr></thead>
        <tbody></tbody>
      </table>
      <p class="verdict">Flagged pairs call about as often as the rest, so dropping them would lose real calls. They stay as flags. Direct awards and calls already published are also built into step 2's target, which counts only competitive calls after the cutoff.</p>
    </div>
    <div class="card" id="c-rank">
      <h3>Ranking the winner among the candidates</h3>
      <p class="muted">Share of awards whose real winner the model puts in its top 5, when the winner is among the candidates (about 90 per award).</p>
      <div class="plot"></div>
      <div class="legend"><span><i class="sw" style="background:var(--accent)"></i>Link model (XGBoost)</span><span><i class="sw" style="background:var(--grey)"></i>Baselines</span></div>
      <p class="verdict" id="v-rank"></p>
    </div>
  </div>
</section>

<section aria-labelledby="h-tbl">
  <h2 id="h-tbl">Every probable call and early warning</h2>
  <p class="muted">Click a row for its top 5 likely suppliers and the reasons behind them.</p>
  <div class="filters" role="search">
    <div class="seg" role="group" aria-label="Which calls">
      <button type="button" data-view="all" aria-pressed="true">All</button>
      <button type="button" data-view="outstanding" aria-pressed="false">Outstanding</button>
      <button type="button" data-view="incumbent" aria-pressed="false">Incumbent renewals</button>
      <button type="button" data-view="early" aria-pressed="false">Early warnings</button>
    </div>
    <select id="f-country" aria-label="Country"><option value="">All countries</option></select>
    <select id="f-cpv" aria-label="CPV group"><option value="">All CPV groups</option></select>
    <select id="f-flag" aria-label="Flag">
      <option value="">Any flags</option><option value="cf">Central framework</option>
      <option value="da">Direct-award route</option><option value="nat">National call, last 3 months</option>
      <option value="none">No flags</option>
    </select>
    <input type="search" id="f-q" placeholder="Search buyer or supplier" aria-label="Search buyer or supplier">
    <span class="count" id="count" aria-live="polite"></span>
  </div>
  <div class="tablewrap">
    <table class="main" id="tbl">
      <thead><tr>
        <th class="num" data-k="rank" tabindex="0">#</th>
        <th data-k="b" tabindex="0">Buyer</th>
        <th data-k="c" tabindex="0">Country</th>
        <th data-k="g" tabindex="0">CPV group</th>
        <th class="num" data-k="p12" tabindex="0">Call chance 12 mo</th>
        <th data-k="s" tabindex="0">Stage</th>
        <th data-k="inc" tabindex="0">Current supplier</th>
        <th class="num" data-k="pk" tabindex="0">Wins again</th>
        <th data-k="top1" tabindex="0">Most likely suppliers</th>
        <th data-k="fl" tabindex="0">Flags</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>
  <div class="pager"><button type="button" id="prev">Previous</button><span id="page"></span><button type="button" id="next">Next</button></div>
</section>

<details>
  <summary>How to read this page</summary>
  <dl>
    <dt>Pair</dt><dd>One public buyer and one 4-digit medtech CPV group, scored by step 2 at 1 December 2026.</dd>
    <dt>Current supplier</dt><dd>The supplier with the most earlier wins in the pair (then the latest). "Wins again" is the link model's chance that it is among the next award's winners. On average it is, only <b id="d-keep"></b> of the time.</dd>
    <dt>Likely suppliers</dt><dd>Candidates are the pair's earlier winners, the buyer's top 25 suppliers and the top 25 in the category and country. Each gets its own chance to win; they do not add up to 1, because one award can have several winners (lots, multi-supplier frameworks). A low top chance means the pair spreads its awards widely: treat the list as a shortlist.</dd>
    <dt>Link model</dt><dd>XGBoost on the buyer-supplier award network, after the OECD OPSI Greece 2026 case: past wins and share in the pair, wins at the buyer, preferential attachment, market share in country and category, recent activity and Adamic-Adar. The network holds <b id="d-wins"></b> wins (TED from Nov 2023, OpenTender 2017–24). Tested on TED awards Sep 2025 to Nov 2026 and on 2023–24 awards.</dd>
    <dt>Flags</dt><dd>Central framework: a central purchasing body called or awarded in the category, in the buyer's country or region, in the last 4 years; the call may come from it instead. Direct-award route: in the last 2 years the pair's last purchase was a direct award with no call since. National call: a call for the pair on a national portal in the challenge data in the last 3 months.</dd>
    <dt>Limits</dt><dd>About a quarter of winners are not among any candidates. Supplier names are only lightly normalised, so one company can be split across spellings. The 0.5 thresholds are placeholders. Supplier history uses OpenTender (CC BY-NC-SA). No contact details are used.</dd>
    <dt>Source</dt><dd>first_iteration/results/step3, built by code/23_filter_match_incumbents.py; page by code/24_build_step3_page.py.</dd>
  </dl>
</details>
</div>

<script>
const K = __KEYS__;
const RAW = __ROWS__;
const S = __SUMMARY__;
const rows = RAW.map((r, i) => { const o = {rank: i + 1}; K.forEach((k, j) => o[k] = r[j]);
  o.top1 = o.t.length ? o.t[0][0] : ''; o.fl = (o.cf ? 1 : 0) + o.da + (o.nat ? 1 : 0); return o; });
const fmt = {
  int: (v) => v.toLocaleString('en-US'),
  pct: (v) => Math.round(v * 100) + '%',
  pct1: (v) => (v * 100).toFixed(1) + '%',
  share: (v) => v < 0.1 ? (v * 100).toFixed(1) + '%' : Math.round(v * 100) + '%',
  dec: (v) => v == null ? '—' : v.toFixed(2),
};
function setText(id, t) { const e = document.getElementById(id); if (e) e.textContent = t; }

/* headline and flow */
const F = S.feed, st = F.stages;
setText('k-out', fmt.int(st['outstanding'] || 0));
setText('k-inc', fmt.int(st['incumbent renewal'] || 0));
setText('k-early', fmt.int(F.early_warnings));
setText('k-top5', fmt.pct1(S.main.model.hit5_in_candidates));
setText('k-auc', S.main.inc.auc_link_model.toFixed(2));
setText('f-in', fmt.int(F.pairs_p12_ge_0_3));
setText('f-drop', fmt.int(st['below threshold'] || 0));
setText('f-drop-ew', fmt.int(rows.filter((r) => r.s === 'below threshold').length));
setText('f-prob', fmt.int((st['outstanding'] || 0) + (st['incumbent renewal'] || 0)));
setText('f-inc', fmt.int(st['incumbent renewal'] || 0));
setText('f-out', fmt.int(st['outstanding'] || 0));
setText('fl-cf', fmt.int(F.probable_flag_central_framework));
setText('fl-da', fmt.int(F.probable_flag_direct_award_route));
setText('fl-nat', fmt.int(F.probable_flag_national_call_last_3m));
setText('d-keep', fmt.pct(S.main.inc.incumbent_keeps_rate));
setText('d-wins', (S.graph.wins / 1e6).toFixed(1) + ' million');

/* filter backtest table */
const FB = S.filters;
document.querySelector('#t-filters tbody').replaceChildren(...[
  ['Probability below 0.5', null], ['Last bought by direct award', FB.f_direct], ['Central framework in the category', FB.f_cpb],
].map(([name, f]) => {
  const tr = document.createElement('tr');
  const cells = f ? [name, fmt.int(f.flagged_rows), fmt.pct(f.call_rate_flagged), fmt.pct(f.call_rate_rest)]
                  : [name + ' (drops the pair)', '', '', ''];
  cells.forEach((c, i) => { const td = document.createElement('td'); td.textContent = c; if (i) td.className = 'num'; tr.append(td); });
  return tr;
}));

/* ranking chart: grouped bars per test, model against two baselines */
const SVGNS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) { const e = document.createElementNS(SVGNS, tag);
  Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v)); if (parent) parent.append(e); return e; }
function rankChart() {
  const box = document.querySelector('#c-rank .plot');
  const W = Math.max(280, box.clientWidth), labW = 150, valW = 48, barH = 12, gap = 6;
  const tests = [['main', 'TED, Sep 2025 – Nov 2026'], ['early', '2023–24, trained before 2023']];
  const series = [['model', 'Link model'], ['history', 'Past wins in the pair'], ['market', 'Market share']];
  const blockH = series.length * (barH + gap) + 26;
  const H = tests.length * blockH;
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': 'Top-5 hit rate by test and method'});
  const sx = (W - labW - valW);
  tests.forEach(([k, title], ti) => {
    const y0 = ti * blockH;
    el('text', {x: 0, y: y0 + 13, class: 'lab', 'font-weight': '600'}, svg).textContent = title + ` (${fmt.int(S[k].model.awards)} awards)`;
    series.forEach(([sk, label], si) => {
      const v = S[k][sk].hit5_in_candidates, y = y0 + 22 + si * (barH + gap);
      el('text', {x: 0, y: y + 10}, svg).textContent = label;
      el('rect', {x: labW, y, width: Math.max(1, v * sx), height: barH, rx: 2,
                  fill: sk === 'model' ? 'var(--accent)' : 'var(--grey)'}, svg);
      el('text', {x: labW + v * sx + 6, y: y + 10, class: 'lab'}, svg).textContent = fmt.pct1(v);
    });
  });
  box.replaceChildren(svg);
}
rankChart();
setText('v-rank', `The pair's own history does most of the work; the network features add ${Math.round((S.main.model.hit5_in_candidates - S.main.history.hit5_in_candidates) * 100)}–${Math.round((S.early.model.hit5_in_candidates - S.early.history.hit5_in_candidates) * 100)} points. The winner is among the candidates for ${fmt.pct(S.main.model.candidate_recall)} of awards; the rest are suppliers new to the buyer and its market.`);

/* table */
const state = {view: 'all', country: '', cpv: '', flag: '', q: '', sort: 'rank', dir: 1, page: 0, open: null};
const PAGE = 50;
function fillSelect(id, values) { const s = document.getElementById(id); values.forEach((v) => s.append(new Option(v, v))); }
fillSelect('f-country', [...new Set(rows.map((r) => r.c))].sort());
fillSelect('f-cpv', [...new Set(rows.map((r) => r.g))].sort());

function filtered() {
  const q = state.q.trim().toLowerCase();
  return rows.filter((r) =>
    (state.view === 'all' ||
     (state.view === 'early' && r.e) ||
     (state.view === 'outstanding' && r.s === 'outstanding') ||
     (state.view === 'incumbent' && r.s === 'incumbent renewal')) &&
    (!state.country || r.c === state.country) && (!state.cpv || r.g === state.cpv) &&
    (!state.flag || (state.flag === 'none' ? r.fl === 0 : !!r[state.flag])) &&
    (!q || r.b.toLowerCase().includes(q) || r.inc.toLowerCase().includes(q) ||
     r.t.some((t) => t[0].toLowerCase().includes(q))));
}

function td(tr, text, cls) { const c = document.createElement('td'); c.textContent = text; if (cls) c.className = cls; tr.append(c); return c; }
function pill(r) { const p = document.createElement('span');
  const k = r.s === 'incumbent renewal' ? 'incumbent' : r.s === 'outstanding' ? 'outstanding' : 'early';
  p.className = 'pill ' + k;
  p.textContent = k === 'incumbent' ? 'Incumbent renewal' : k === 'outstanding' ? (r.e ? 'Outstanding · early' : 'Outstanding') : 'Early warning';
  return p; }
function chips(r) { const out = [];
  const add = (t, title) => { const c = document.createElement('span'); c.className = 'chip'; c.textContent = t; if (title) c.title = title; out.push(c); };
  if (r.cf) add('central framework', r.cf); if (r.da) add('direct award'); if (r.nat) add('national call ' + r.nat);
  return out; }

function detailRow(r) {
  const tr = document.createElement('tr'); tr.className = 'detail';
  const cell = document.createElement('td'); cell.colSpan = 10; tr.append(cell);
  const grid = document.createElement('div'); grid.className = 'detail-grid'; cell.append(grid);
  const left = document.createElement('div');
  const t = document.createElement('table'); t.className = 'mini';
  t.innerHTML = '<thead><tr><th class="num">#</th><th>Likely supplier</th><th class="num">Chance to win</th><th class="num">Wins in pair</th><th class="num">Wins at buyer</th><th class="num">Share of category in country</th></tr></thead>';
  const tb = document.createElement('tbody');
  r.t.forEach((s, i) => { const row = document.createElement('tr');
    td(row, i + 1, 'num'); td(row, s[0] || '—');
    const p = td(row, fmt.dec(s[1]), 'num'); const m = document.createElement('span'); m.className = 'meter';
    const f = document.createElement('i'); f.style.width = Math.round((s[1] || 0) * 100) + '%'; m.append(f); p.append(m);
    td(row, fmt.int(s[2]), 'num'); td(row, fmt.int(s[3]), 'num'); td(row, s[4] == null ? '—' : fmt.share(s[4]), 'num');
    tb.append(row); });
  if (!r.t.length) { const row = document.createElement('tr'); td(row, '').colSpan = 6; row.firstChild.textContent = 'No candidates: no supplier history for this buyer or category.'; tb.append(row); }
  t.append(tb); left.append(t);
  const right = document.createElement('dl');
  const add = (k, v) => { const dt = document.createElement('dt'); dt.textContent = k; const dd = document.createElement('dd'); dd.textContent = v; right.append(dt, dd); };
  add('Expected window', r.w || 'within 12 months');
  add('Call chance 6 / 12 mo', `${fmt.dec(r.p6)} / ${fmt.dec(r.p12)}`);
  add('Evidence', r.ev || '—');
  add('Current supplier', r.inc ? `${r.inc}: ${r.iw} earlier wins in the pair, last ${r.im} months ago` : 'none on record');
  add('Candidates scored', fmt.int(r.nc));
  if (r.cf) add('Central framework', r.cf);
  if (r.nat) add('National call', r.nat);
  add('Buyer in challenge data', r.ch ? 'yes' : 'no');
  grid.append(left, right);
  return tr;
}

function render() {
  const list = filtered();
  setText('count', `${fmt.int(list.length)} pairs shown`);
  const k = state.sort, d = state.dir;
  const sorted = [...list].sort((a, b) => { const x = a[k], y = b[k];
    if (x == null && y == null) return 0; if (x == null || x === '') return 1; if (y == null || y === '') return -1;
    return (typeof x === 'number' ? x - y : String(x).localeCompare(String(y))) * d; });
  const pages = Math.max(1, Math.ceil(sorted.length / PAGE));
  state.page = Math.min(state.page, pages - 1);
  const slice = sorted.slice(state.page * PAGE, state.page * PAGE + PAGE);
  const out = [];
  slice.forEach((r) => {
    const tr = document.createElement('tr'); tr.className = 'r' + (state.open === r.rank ? ' open' : '');
    tr.tabIndex = 0; tr.setAttribute('aria-expanded', String(state.open === r.rank));
    td(tr, r.rank, 'num'); td(tr, r.b, 'buyer'); td(tr, r.c); td(tr, r.g, 'g');
    const p = td(tr, fmt.dec(r.p12), 'num'); const m = document.createElement('span'); m.className = 'meter';
    const f = document.createElement('i'); f.style.width = Math.round((r.p12 || 0) * 100) + '%'; m.append(f); p.append(m);
    td(tr, '').append(pill(r));
    td(tr, r.inc || '—'); td(tr, fmt.dec(r.pk), 'num');
    td(tr, r.t.slice(0, 3).map((s) => `${s[0]} (${fmt.dec(s[1])})`).join('; ') || '—', 'sup');
    td(tr, '').append(...chips(r));
    const toggle = () => { state.open = state.open === r.rank ? null : r.rank; render(); };
    tr.addEventListener('click', toggle);
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
    out.push(tr);
    if (state.open === r.rank) out.push(detailRow(r));
  });
  document.querySelector('#tbl tbody').replaceChildren(...out);
  document.querySelectorAll('#tbl th').forEach((th) => th.setAttribute('aria-sort', th.dataset.k === k ? (d > 0 ? 'ascending' : 'descending') : 'none'));
  setText('page', `Page ${state.page + 1} of ${pages}`);
  document.getElementById('prev').disabled = state.page === 0;
  document.getElementById('next').disabled = state.page >= pages - 1;
}

const reset = () => { state.page = 0; state.open = null; render(); };
document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => {
  state.view = b.dataset.view;
  document.querySelectorAll('.seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  reset(); }));
document.getElementById('f-country').addEventListener('change', (e) => { state.country = e.target.value; reset(); });
document.getElementById('f-cpv').addEventListener('change', (e) => { state.cpv = e.target.value; reset(); });
document.getElementById('f-flag').addEventListener('change', (e) => { state.flag = e.target.value; reset(); });
document.getElementById('f-q').addEventListener('input', (e) => { state.q = e.target.value; reset(); });
document.getElementById('prev').addEventListener('click', () => { state.page--; state.open = null; render(); });
document.getElementById('next').addEventListener('click', () => { state.page++; state.open = null; render(); });
document.querySelectorAll('#tbl th').forEach((th) => {
  const go = () => { const k = th.dataset.k;
    if (state.sort === k) state.dir = -state.dir; else { state.sort = k; state.dir = ['p12', 'pk', 'fl'].includes(k) ? -1 : 1; }
    reset(); };
  th.addEventListener('click', go);
  th.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
});
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(rankChart, 120); });
render();
</script>
</body>
</html>
"""


    keys, rows = build_rows()
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("__KEYS__", dump(keys)).replace("__ROWS__", dump(rows))
            .replace("__SUMMARY__", dump(summary())))
    OUT.write_text(html, encoding="utf-8")
    print(OUT, f"{len(rows)} rows, {len(html) / 1e6:.2f} MB")


# ----------------------------------------------------------------------------------------------------
# foresight_page  (new: whiteboard steps 5 and 6)
# ----------------------------------------------------------------------------------------------------
def foresight_page():
    """Build foresight_2027.html: the feed per company (step 5, TenderKG-style graph) with each tender's predicted
call brief (step 6). Reads results/step5 and results/step6. Self-contained, works offline, same look as the
step-3 page. Holds the actionable deals (types 1-3); the watch lists stay in the CSVs."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    R5, R6 = ROOT / "results" / "step5", ROOT / "results" / "step6"
    OUT = ROOT / "foresight_2027.html"
    r3 = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)

    t = pd.read_csv(R5 / "step5_tenders_2027.csv")
    t = t[t.deal_type.str.match(r"^[123]")].reset_index(drop=True)
    briefs = {}
    with open(R6 / "step6_briefs_2027.jsonl") as fh:
        for line in fh:
            b = json.loads(line)
            briefs[b["tender_id"]] = b
    nodes = pd.read_parquet(R5 / "graph_nodes.parquet")
    edges = pd.read_parquet(R5 / "graph_edges.parquet")
    nn = nodes.set_index("id")
    url = nn["attrs"].map(lambda a: json.loads(a).get("url"))
    want = set(t.tender_id)
    trig = edges[(edges.type == "TRIGGERED_BY") & edges.src.isin(want)]
    evid = edges[edges.type == "EVIDENCED_BY"]
    TEDP = "https://ted.europa.eu/en/notice/-/detail/"
    short_url = lambda u: u[len(TEDP):] if u.startswith(TEDP) else u   # the page rebuilds TED links from the number
    ev = evid.assign(u=evid.dst.map(url)).groupby("src").u.agg(lambda s: [short_url(x) for x in s if isinstance(x, str)][:3])
    sigs = {k: [[nn.name[s], ev.get(s, [])] for s in g.dst] for k, g in trig.groupby("src")}
    rel = edges[(edges.type == "RELEVANT_TO") & edges.dst.isin(want)].copy()
    rel["relevance"] = rel["attrs"].map(lambda a: json.loads(a).get("relevance"))
    rel = rel.sort_values("relevance", ascending=False)
    bidders = {k: [[nn.name[s], r3(v)] for s, v in zip(g.src[:6], g.relevance[:6])] for k, g in rel.groupby("dst")}
    LV = {"buyer": "the buyer's own calls", "peers": "similar buyers' calls", "country": "calls in this group in the country",
          "europe": "calls in this group in Europe", "pin": "the PIN", "step 2 signals": "step 2 signals",
          "buyer documents": "the buyer's 2026 documents", "group documents": "this group's 2026 documents"}
    short = {"1 open renewal": "1", "2 new category, known buyer": "2", "3 new buyer": "3", "1 open renewal + 3 new buyer": "1+3"}
    idx, T, REGS = {}, [], {}
    for x in t.itertuples():
        b = briefs.get(x.tender_id, {})
        for l in b.get("lines", []):
            if l["field"] == "regulation":        # the same text for every tender in the group: stored once
                REGS[x.cpv_group] = l["text"]
        lines = [[l["field"], "" if l["field"] == "regulation" else l["text"], LV.get(l.get("level") or "", l.get("level") or ""),
                  [short_url(s["url"]) for s in l.get("sources", [])[:3]], (l.get("example") or "")[:150]]
                 for l in b.get("lines", [])]
        idx[x.tender_id] = len(T)
        T.append([x.buyer_name, x.country, x.cpv_group, short.get(x.deal_type, x.deal_type),
                  x.expected_window if isinstance(x.expected_window, str) else "within 12 months", r3(x.p_call_12m),
                  r3(x.rank_score), x.incumbent_step3 if isinstance(x.incumbent_step3, str) else "",
                  r3(x.p_incumbent_keeps_step3), r3(x.single_bid_rate), sigs.get(x.tender_id, []),
                  bidders.get(x.tender_id, []), x.context if isinstance(x.context, str) else "",
                  b.get("confidence", ""), lines])
    tkeys = ["b", "c", "g", "dt", "w", "p", "s", "inc", "pk", "sb", "sig", "bid", "ctx", "conf", "br"]
    f = pd.read_csv(R5 / "step5_company_feed_2027.csv")
    f = f[f.tender_id.isin(want)]
    C = []
    for name, g in f.groupby("supplier_name"):
        C.append([name, [[idx[tid], r3(rv), int(role != "opportunity")] for tid, rv, role in zip(g.tender_id, g.relevance, g.role)]])
    C.sort(key=lambda c: -len(c[1]))
    s5 = json.loads((R5 / "step5_summary.json").read_text())
    s6 = json.loads((R6 / "step6_summary.json").read_text())
    S = {"s5": {k: s5[k] for k in ("nodes", "edges", "traceability", "company_feed", "tenders_by_deal_type")},
         "s6": {k: s6[k] for k in ("test", "test_n", "chosen", "blocks", "briefs_2027", "fields", "documents")},
         "n_tenders": len(T), "n_companies": len(C), "regs": REGS}
    TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tender Foresight 2027 · Steps 5 and 6: the feed per company and the predicted call</title>
<style>
:root{
  --bg:#f6f7f8;--panel:#ffffff;--fg:#17202a;--muted:#5d6b78;--line:#dde3e8;
  --accent:#0b6e75;--accent-soft:#d7eeef;--warm:#b4561f;--warm-soft:#f7e3d6;--grey:#9aa6b0;
  --font:"Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif;--display:"Space Grotesk","Inter","Segoe UI",sans-serif;
  color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#11171c;--panel:#182129;--fg:#e3e9ee;--muted:#98a6b2;--line:#2a3640;
  --accent:#4fc0c7;--accent-soft:#173539;--warm:#ee9a62;--warm-soft:#3b2717;--grey:#5f6d78;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 var(--font);
  padding:32px max(16px,env(safe-area-inset-right)) 64px max(16px,env(safe-area-inset-left))}
.wrap{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:28px}
h1,h2,h3{font-family:var(--display);margin:0;text-wrap:balance;letter-spacing:-.01em}
h1{font-size:clamp(26px,4vw,36px);font-weight:700}
h2{font-size:19px;font-weight:600}
h3{font-size:15px;font-weight:600}
p{margin:0;max-width:78ch}
a{color:var(--accent)}
.eyebrow{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.muted{color:var(--muted);font-size:13px}
header,section{display:flex;flex-direction:column;gap:12px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:2px;min-width:0}
.kpi .v{font-family:var(--display);font-size:28px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .l{font-size:12.5px;color:var(--muted)}
.ev{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;display:flex;flex-direction:column;gap:10px;min-width:0}
.mini{border-collapse:collapse;width:100%;font-size:13px}
.mini th,.mini td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
.mini th{font-size:12px;font-weight:600;color:var(--muted)}
.mini td.num,.mini th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.mini td.win{font-weight:600}
.verdict{font-size:12.5px;color:var(--muted)}
.schema{display:flex;flex-wrap:wrap;gap:6px}
.chip{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:4px;border:1px solid var(--line);color:var(--muted);white-space:nowrap}
.chip b{color:var(--fg);font-weight:600}
.filters{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);
  display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--panel)}
.seg button{border:0;background:transparent;color:var(--fg);font:inherit;font-size:13px;padding:7px 12px;cursor:pointer}
.seg button+button{border-left:1px solid var(--line)}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--panel)}
select,input[type=search]{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px;min-width:0}
input[type=search]{flex:1 1 220px}
button:focus-visible,select:focus-visible,input:focus-visible,tr:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.count{margin-left:auto;font-size:13px;color:var(--muted)}
.picks{display:flex;flex-wrap:wrap;gap:6px}
.picks button{font:inherit;font-size:12.5px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:3px 10px;cursor:pointer}
.picks button[aria-pressed="true"]{background:var(--accent-soft);border-color:var(--accent)}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px}
table.main{border-collapse:collapse;width:100%;font-size:13px}
.main th,.main td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
.main th{font-size:12px;font-weight:600;color:var(--muted);white-space:nowrap;background:var(--panel)}
.main td.num,.main th.num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
td.buyer{min-width:200px}td.sup{min-width:220px;color:var(--muted)}
tbody tr.r{cursor:pointer}
tbody tr.r:hover,tbody tr.open{background:var(--accent-soft)}
tr.detail td{background:var(--bg);padding:12px 14px 16px}
.dgrid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:20px;position:sticky;left:14px;width:min(1120px,calc(100vw - 72px))}
@media (max-width:760px){.dgrid{grid-template-columns:minmax(0,1fr)}}
.brief{border:1px solid var(--line);border-radius:8px;background:var(--panel);overflow:hidden}
.brief .h{background:var(--accent-soft);padding:7px 12px;font-size:12.5px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
.brief ol{margin:0;padding:10px 12px 12px 30px;display:flex;flex-direction:column;gap:7px;font-size:13px}
.src{font-size:11.5px;color:var(--muted)}
.src a{margin-right:6px}
.ex{font-size:12px;color:var(--muted);font-style:italic;display:block;margin-top:2px}
.side{display:flex;flex-direction:column;gap:12px;font-size:13px}
.side ul{margin:0;padding-left:18px;display:flex;flex-direction:column;gap:5px}
.pill{display:inline-block;font-size:11.5px;padding:1px 8px;border-radius:999px;white-space:nowrap;border:1px solid var(--line)}
.pill.t1{background:var(--accent-soft);border-color:transparent}
.pill.t2{background:var(--warm-soft);border-color:transparent}
.pill.own{color:var(--muted)}
.meter{display:inline-block;width:46px;height:6px;border-radius:3px;background:var(--line);vertical-align:middle;margin-left:6px;overflow:hidden}
.meter i{display:block;height:100%;background:var(--accent)}
.pager{display:flex;gap:8px;align-items:center;justify-content:flex-end;font-size:13px;color:var(--muted)}
.pager button{font:inherit;font-size:13px;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
.pager button:disabled{opacity:.4;cursor:default}
details{border-top:1px solid var(--line);padding-top:14px;font-size:13.5px;color:var(--muted)}
summary{cursor:pointer;color:var(--fg);font-weight:600}
details dl{display:grid;grid-template-columns:minmax(0,max-content) minmax(0,1fr);gap:8px 18px;margin:12px 0 0}
details dt{color:var(--fg)}details dd{margin:0}
.empty{padding:18px;color:var(--muted);font-size:13px}
@media (max-width:560px){details dl{grid-template-columns:minmax(0,1fr)}.count{margin-left:0}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <span class="eyebrow">PromptHack 05 · Tender Foresight Pipeline · steps 5 and 6 of 6 · cutoff 1 Dec 2026 · <a href="step3_2027.html">step 3</a> · <a href="feed_2027.html">2027 feed</a></span>
  <h1>Each company's 2027 tenders, and what each call will ask for</h1>
  <p>Step 5 writes every predicted tender into a knowledge graph (after TenderKG) with its reasons, the notices behind them, its incumbent and the suppliers likely to bid. Step 6 drafts each call before it is published: procedure, lots, award and selection criteria, value and timeline, every line traced to the earlier calls it came from.</p>
</header>

<section class="kpis" aria-label="Headline figures">
  <div class="kpi"><span class="v" id="k-t"></span><span class="l">Deals on this page (types 1–3)</span></div>
  <div class="kpi"><span class="v" id="k-c"></span><span class="l">Companies with a feed</span></div>
  <div class="kpi"><span class="v" id="k-ev"></span><span class="l">Tenders with a linked notice behind their prediction</span></div>
  <div class="kpi"><span class="v" id="k-b"></span><span class="l">Briefs from the buyer's own calls (high or medium confidence)</span></div>
  <div class="kpi"><span class="v" id="k-bt"></span><span class="l">Backtest: brief fields that beat the country baseline</span></div>
</section>

<section aria-labelledby="h-ev">
  <h2 id="h-ev">How it is built, and how well the brief predicts the call</h2>
  <div class="ev">
    <div class="card">
      <h3>The graph (step 5)</h3>
      <p class="muted">TenderKG's node types where the data has them (Company, Tender, CPV, Region, Amount), plus what a prediction needs: the signals and the notices that evidence them.</p>
      <div class="schema" id="nodes"></div>
      <div class="schema" id="edges"></div>
      <p class="verdict">Step 5 adds no model of its own: its accuracy is that of steps 2–4. What it adds is traceability: every tender links to the notices behind it.</p>
    </div>
    <div class="card">
      <h3>Backtest of the brief (step 6)</h3>
      <p class="muted" id="bt-note"></p>
      <select id="bt-sub" aria-label="Which calls"><option value="all">All test calls</option><option value="buyer has calls in group">Buyer has earlier calls in the group</option><option value="no own calls in group">No earlier calls in the group (peers and country)</option><option value="PIN 1-12 months before">A PIN 1–12 months before</option></select>
      <table class="mini" id="t-bt"><thead><tr><th>Field (right when…)</th><th class="num">Brief</th><th class="num">Country baseline</th><th class="num">Calls</th></tr></thead><tbody></tbody></table>
      <p class="verdict" id="bt-verdict"></p>
    </div>
  </div>
</section>

<section aria-labelledby="h-x">
  <h2 id="h-x">Explore</h2>
  <div class="filters" role="search">
    <div class="seg" role="group" aria-label="View">
      <button type="button" data-view="company" aria-pressed="true">By company</button>
      <button type="button" data-view="tender" aria-pressed="false">By tender</button>
    </div>
    <input type="search" id="q" placeholder="Company name, e.g. Siemens, Medtronic, B. Braun" aria-label="Search">
    <select id="f-type" aria-label="Deal type"><option value="">All deal types</option><option value="1">1 · open renewal</option><option value="2">2 · new category, known buyer</option><option value="3">3 · new buyer</option></select>
    <select id="f-country" aria-label="Country"><option value="">All countries</option></select>
    <span class="count" id="count" aria-live="polite"></span>
  </div>
  <div class="picks" id="picks" aria-label="Matching companies"></div>
  <div class="tablewrap"><table class="main" id="tbl"><thead></thead><tbody></tbody></table></div>
  <div class="pager"><button type="button" id="prev">Previous</button><span id="page"></span><button type="button" id="next">Next</button></div>
</section>

<details>
  <summary>How to read this page</summary>
  <dl>
    <dt>Deal types</dt><dd>1: a call is likely and the current supplier is unlikely to keep the business. 2: a known medtech buyer is likely to call in a group it has never bought in. 3: a buyer new to medtech. Watch lists (below threshold, strong incumbents) are in results/step5/step5_tenders_2027.csv.</dd>
    <dt>Company feed</dt><dd>Step 4's top 25 tenders for the company where it is not the incumbent, ranked by chance of a call × relevance, plus its own renewals. Competitors are the other suppliers step 4 ranks highest for the same tender.</dd>
    <dt>Signals</dt><dd>Why step 2 expects the call: contract end, buying cycle, PIN or consultation, modifications, direct award, imaging cycle, EU funds, season, central framework, a recent national call; for types 2 and 3 the new-category or new-buyer evidence. Each links to the notices it was read from.</dd>
    <dt>Call brief</dt><dd>Each line comes from the nearest level with enough calls: the buyer's own calls in the group, then its graph peers (buyers in the same country whose suppliers overlap most), then the country, then Europe. A PIN in the last 12 months overrides history for what it states. Requirements come from the buyer's 2026 documents where the challenge data has them. Confidence is high when four or more lines come from the buyer itself.</dd>
    <dt>Limits</dt><dd>Call content exists only for eForms notices (from Nov 2023). Values in other currencies use fixed 2025 rates. The template stands in for the board's LLM; nothing in a brief is generated without a source. Supplier history uses OpenTender (CC BY-NC-SA). No contact details are shown; e-mails and phone numbers are removed from quoted text.</dd>
    <dt>Source</dt><dd>first_iteration/results/step5 (pipeline/graph.py) and results/step6 (pipeline/brief.py); page by pipeline/pages.py (foresight_page).</dd>
  </dl>
</details>
</div>

<script>
const TK = __TKEYS__;
const T = __T__.map((r, i) => { const o = {i}; TK.forEach((k, j) => o[k] = r[j]); return o; });
const C = __C__;
const S = __S__;
const fmt = {int: (v) => v.toLocaleString('en-US'), pct: (v) => Math.round(v * 100) + '%', dec: (v) => v == null ? '—' : v.toFixed(2)};
function setText(id, t) { const e = document.getElementById(id); if (e) e.textContent = t; }
function td(tr, text, cls) { const c = document.createElement('td'); c.textContent = text; if (cls) c.className = cls; tr.append(c); return c; }
function link(u, label) { const a = document.createElement('a'); const full = /^\d+-\d{4}$/.test(u) ? 'https://ted.europa.eu/en/notice/-/detail/' + u : u;
  if (/^https:\/\//.test(full)) a.href = full; a.target = '_blank'; a.rel = 'noopener'; a.textContent = label || (/^\d+-\d{4}$/.test(u) ? 'TED ' + u : 'link'); return a; }

/* headline */
const tr5 = S.s5.traceability, b6 = S.s6.briefs_2027;
setText('k-t', fmt.int(S.n_tenders));
setText('k-c', fmt.int(S.n_companies));
setText('k-ev', fmt.pct(tr5.actionable_tenders_with_an_evidence_url));
setText('k-b', fmt.pct(((b6.confidence.high || 0) + (b6.confidence.medium || 0)) / b6.n));
const chosen = S.s6.chosen, base = 'country x group baseline';
function btRows(sub) {
  return Object.entries(S.s6.test).filter(([k]) => k.split(' | ')[0] === sub).map(([k, v]) => {
    const f = k.split(' | ')[1]; return {f, b: sub.startsWith('PIN') ? v['brief + PIN'] : v[chosen], b0: sub.startsWith('PIN') ? v['brief (min_own=1)'] : v[base],
      n: (S.s6.test_n[k] || {})[sub.startsWith('PIN') ? 'brief + PIN' : chosen]}; }).filter((r) => r.b != null);
}
const allRows = btRows('all');
setText('k-bt', `${allRows.filter((r) => r.b > r.b0 + 0.005).length} of ${allRows.length}`);
setText('bt-note', `Each call published ${S.s6.blocks.test[0]} to ${S.s6.blocks.test[1]} is drafted from what was published at least 6 months before it, then compared with what it asked. Validation (${S.s6.blocks.val[0]} to ${S.s6.blocks.val[1]}) chose ${chosen}.`);
function drawBt() {
  const sub = document.getElementById('bt-sub').value, rows = btRows(sub);
  const head = document.querySelectorAll('#t-bt th');
  head[1].textContent = sub.startsWith('PIN') ? 'Brief + PIN' : 'Brief'; head[2].textContent = sub.startsWith('PIN') ? 'Brief, no PIN' : 'Country baseline';
  document.querySelector('#t-bt tbody').replaceChildren(...rows.map((r) => { const tr = document.createElement('tr');
    td(tr, S.s6.fields[r.f] || r.f); td(tr, fmt.pct(r.b), 'num' + (r.b > r.b0 + 0.005 ? ' win' : '')); td(tr, r.b0 == null ? '—' : fmt.pct(r.b0), 'num'); td(tr, r.n == null ? '' : fmt.int(r.n), 'num'); return tr; }));
  const w = rows.filter((r) => r.b0 != null && r.b > r.b0 + 0.005).length;
  setText('bt-verdict', `${w} of ${rows.length} fields better than the comparison (bold). The scores are shares of test calls, except the selection criteria (average overlap) and title text (average similarity).`);
}
document.getElementById('bt-sub').addEventListener('change', drawBt); drawBt();
document.getElementById('nodes').replaceChildren(...Object.entries(S.s5.nodes).map(([k, v]) => { const c = document.createElement('span'); c.className = 'chip'; c.innerHTML = '<b></b> '; c.firstChild.textContent = k; c.append(fmt.int(v)); return c; }));
document.getElementById('edges').replaceChildren(...Object.entries(S.s5.edges).map(([k, v]) => { const c = document.createElement('span'); c.className = 'chip'; c.textContent = `${k} ${fmt.int(v)}`; return c; }));

/* explorer */
const state = {view: 'company', q: '', type: '', country: '', company: null, page: 0, open: null};
const PAGE = 40;
[...new Set(T.map((t) => t.c))].sort().forEach((c) => document.getElementById('f-country').append(new Option(c, c)));
function typeOk(t) { return !state.type || t.dt.split('+').includes(state.type); }
function pill(t, own) { const p = document.createElement('span'); p.className = 'pill ' + (own ? 'own' : t.dt.startsWith('1') ? 't1' : 't2');
  p.textContent = own ? 'own renewal' : ({'1': 'open renewal', '2': 'new category', '3': 'new buyer', '1+3': 'open renewal, new buyer'})[t.dt] || t.dt; return p; }
function meter(cell, v) { const m = document.createElement('span'); m.className = 'meter'; const f = document.createElement('i'); f.style.width = Math.round((v || 0) * 100) + '%'; m.append(f); cell.append(m); }

function detail(t, self) {
  const tr = document.createElement('tr'); tr.className = 'detail'; const cell = document.createElement('td'); cell.colSpan = 9; tr.append(cell);
  const g = document.createElement('div'); g.className = 'dgrid'; cell.append(g);
  const b = document.createElement('div'); b.className = 'brief';
  const h = document.createElement('div'); h.className = 'h'; const h1 = document.createElement('b'); h1.textContent = 'Predicted call brief';
  const h2 = document.createElement('span'); h2.textContent = 'confidence: ' + (t.conf || 'n/a'); h.append(h1, h2); b.append(h);
  const ol = document.createElement('ol');
  if (!t.br.length) { const li = document.createElement('li'); li.textContent = 'No brief: no group or no calls to learn from.'; ol.append(li); }
  t.br.forEach(([f, text, lvl, srcs, ex]) => { const li = document.createElement('li'); li.append(f === 'regulation' ? (S.regs[t.g] || '') : text);
    const s = document.createElement('div'); s.className = 'src'; s.append((lvl ? 'from ' + lvl : 'source') + ': ');
    srcs.forEach((u) => { s.append(link(u), ' '); }); li.append(s);
    if (ex) { const e = document.createElement('span'); e.className = 'ex'; e.textContent = '“' + ex + '”'; li.append(e); }
    ol.append(li); });
  b.append(ol);
  const side = document.createElement('div'); side.className = 'side';
  const add = (title, items) => { const w = document.createElement('div'); const hh = document.createElement('h3'); hh.textContent = title; const ul = document.createElement('ul'); items.forEach((x) => ul.append(x)); w.append(hh, ul); side.append(w); };
  add('Why it is predicted', t.sig.map(([s, us]) => { const li = document.createElement('li'); li.append(s + ' '); us.forEach((u, i) => li.append(link(u, `[${i + 1}]`))); return li; }));
  add('Likely bidders (step 4 relevance)', t.bid.filter(([n]) => n !== self).map(([n, v]) => { const li = document.createElement('li'); li.textContent = `${n} (${fmt.dec(v)})`; return li; }));
  const facts = [`Incumbent: ${t.inc || 'none on record'}${t.pk != null ? ` (keeps it: ${fmt.dec(t.pk)})` : ''}`,
                 `Single-bid share of past awards: ${t.sb == null ? '—' : fmt.pct(t.sb)}`];
  if (t.ctx) facts.push(t.ctx);
  add('Context', facts.map((x) => { const li = document.createElement('li'); li.textContent = x; return li; }));
  g.append(b, side); return tr;
}

function companyMatches() {
  const q = state.q.trim().toLowerCase(); if (q.length < 2) return [];
  return C.filter((c) => c[0].toLowerCase().includes(q)).slice(0, 24);
}
function rowsNow() {
  if (state.view === 'company') {
    if (state.company == null) return [];
    return C[state.company][1].map(([ti, rel, own]) => ({t: T[ti], rel, own}))
      .filter((r) => typeOk(r.t) && (!state.country || r.t.c === state.country))
      .sort((a, b) => a.own - b.own || (b.t.p * (b.rel || 0)) - (a.t.p * (a.rel || 0)));
  }
  const q = state.q.trim().toLowerCase();
  return T.filter((t) => typeOk(t) && (!state.country || t.c === state.country) &&
      (!q || t.b.toLowerCase().includes(q) || t.bid.some(([n]) => n.toLowerCase().includes(q)) || t.inc.toLowerCase().includes(q)))
    .map((t) => ({t}));
}
function drawPicks() {
  const box = document.getElementById('picks');
  if (state.view !== 'company') { box.replaceChildren(); return; }
  const m = companyMatches();
  box.replaceChildren(...m.map((c) => { const b = document.createElement('button'); b.type = 'button'; const k = C.indexOf(c);
    b.setAttribute('aria-pressed', String(state.company === k)); b.textContent = `${c[0]} (${c[1].length})`;
    b.addEventListener('click', () => { state.company = k; state.page = 0; state.open = null; render(); }); return b; }));
}
function render() {
  drawPicks();
  const head = document.querySelector('#tbl thead');
  const cols = state.view === 'company'
    ? ['Buyer', 'Country', 'CPV group', 'Deal', 'Window', 'Call chance', 'Fit', 'Competitors', 'Brief']
    : ['Buyer', 'Country', 'CPV group', 'Deal', 'Window', 'Call chance', 'Incumbent', 'Likely bidders', 'Brief'];
  const hr = document.createElement('tr'); cols.forEach((c, i) => { const th = document.createElement('th'); th.textContent = c; if (i === 5 || i === 6 && state.view === 'company') th.className = 'num'; hr.append(th); });
  head.replaceChildren(hr);
  const list = rowsNow();
  const body = document.querySelector('#tbl tbody');
  if (state.view === 'company' && state.company == null) {
    const tr = document.createElement('tr'); const c = td(tr, 'Type at least two letters of a company name, then pick it above.', 'empty'); c.colSpan = 9; body.replaceChildren(tr);
    setText('count', ''); setText('page', ''); return;
  }
  setText('count', state.view === 'company' ? `${C[state.company][0]}: ${fmt.int(list.length)} tenders` : `${fmt.int(list.length)} tenders`);
  const pages = Math.max(1, Math.ceil(list.length / PAGE)); state.page = Math.min(state.page, pages - 1);
  const out = [];
  list.slice(state.page * PAGE, state.page * PAGE + PAGE).forEach((r) => {
    const t = r.t, self = state.view === 'company' ? C[state.company][0] : null, key = t.i;
    const tr = document.createElement('tr'); tr.className = 'r' + (state.open === key ? ' open' : ''); tr.tabIndex = 0;
    tr.setAttribute('aria-expanded', String(state.open === key));
    td(tr, t.b, 'buyer'); td(tr, t.c); td(tr, t.g); td(tr, '').append(pill(t, r.own)); td(tr, t.w);
    meter(td(tr, fmt.dec(t.p), 'num'), t.p);
    if (state.view === 'company') { td(tr, r.own ? '—' : fmt.dec(r.rel), 'num');
      td(tr, t.bid.filter(([n]) => n !== self).slice(0, 3).map(([n]) => n).join('; ') || '—', 'sup'); }
    else { td(tr, t.inc || '—'); td(tr, t.bid.slice(0, 3).map(([n]) => n).join('; ') || '—', 'sup'); }
    const firstLines = t.br.filter(([f]) => ['procedure', 'award', 'value'].includes(f)).map((l) => l[1]);
    td(tr, firstLines.join(' · ') || '—', 'sup');
    const toggle = () => { state.open = state.open === key ? null : key; render(); };
    tr.addEventListener('click', toggle);
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
    out.push(tr); if (state.open === key) out.push(detail(t, self));
  });
  body.replaceChildren(...out);
  setText('page', `Page ${state.page + 1} of ${pages}`);
  document.getElementById('prev').disabled = state.page === 0;
  document.getElementById('next').disabled = state.page >= pages - 1;
}
document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => {
  state.view = b.dataset.view; state.page = 0; state.open = null;
  document.querySelectorAll('.seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  document.getElementById('q').placeholder = state.view === 'company' ? 'Company name, e.g. Siemens, Medtronic, B. Braun' : 'Search buyer, incumbent or bidder';
  render(); }));
document.getElementById('q').addEventListener('input', (e) => { state.q = e.target.value; state.page = 0; state.open = null;
  if (state.view === 'company') { const m = companyMatches(); if (m.length === 1) state.company = C.indexOf(m[0]); } render(); });
document.getElementById('f-type').addEventListener('change', (e) => { state.type = e.target.value; state.page = 0; render(); });
document.getElementById('f-country').addEventListener('change', (e) => { state.country = e.target.value; state.page = 0; render(); });
document.getElementById('prev').addEventListener('click', () => { state.page--; state.open = null; render(); });
document.getElementById('next').addEventListener('click', () => { state.page++; state.open = null; render(); });
render();
</script>
</body>
</html>
"""
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str).replace("</", "<\\/")
    html = (TEMPLATE.replace("__TKEYS__", dump(tkeys)).replace("__T__", dump(T)).replace("__C__", dump(C))
            .replace("__S__", dump(S)))
    OUT.write_text(html, encoding="utf-8")
    print(OUT, f"{len(T)} tenders, {len(C)} companies, {len(html) / 1e6:.2f} MB")
