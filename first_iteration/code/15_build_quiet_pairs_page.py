"""Step 15: list every quiet pair for 2027 and build a page to explore them (first_iteration/quiet_pairs_2027.html).

A quiet pair is a buyer x CPV group with no medtech call in the 12 months before the 1 Dec 2026 cutoff.
For each one: the 2027 chance of a call (step 9's model), whether the whole buyer is silent in medtech or
still buys in other groups, the buyer type, how long the pair has been silent, its call history, and the
institution signals from steps 10-12 (health building works, equipment maintenance, hospital IT, EU funds).
UK buyers are left out (no TED notices after Brexit).
Outputs: results/buyer_level/quiet_pairs_2027.csv and quiet_pairs_2027.html (self-contained, works offline)."""
import json, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "buyer_level"


def build():
    f = pd.read_csv(RES / "feed_2027_all_pairs.csv")
    f = f[f.quiet_pair & (f.country != "GB")].copy()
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
  <div class="kpi"><span class="v" id="k-all"></span><span class="l">Quiet pairs (UK left out)</span></div>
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


if __name__ == "__main__":
    q = build()
    keys, rows, hist = page_data(q)
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__KEYS__", dump(keys)).replace("__ROWS__", dump(rows)).replace("__HIST__", dump(hist))
    out = ROOT / "quiet_pairs_2027.html"
    out.write_text(html, encoding="utf-8")
    print(out, f"{len(rows)} quiet pairs, {len(html) / 1e6:.2f} MB")
    print(q.buyer_state.value_counts().to_dict(), (q.institution_signals != "").sum())
