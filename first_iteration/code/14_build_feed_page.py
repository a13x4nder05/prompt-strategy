"""Step 14: build a standalone HTML page to explore the 2027 feed (first_iteration/feed_2027.html).

Reads results/buyer_level/feed_2027_probable.csv and feed_2027_early_warnings.csv, and the headline scores
from model_summary.json, and writes one self-contained file: data, styles and scripts inline, no library,
works offline. Rerun after step 9 to refresh it."""
import json, pathlib
import pandas as pd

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


if __name__ == "__main__":
    keys, rows = build_rows()
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("__KEYS__", dump(keys)).replace("__ROWS__", dump(rows))
            .replace("__SUMMARY__", dump(summary())))
    OUT.write_text(html, encoding="utf-8")
    print(OUT, f"{len(rows)} rows, {len(html) / 1e6:.2f} MB")
