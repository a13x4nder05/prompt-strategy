"""Step 24: build a standalone HTML page for whiteboard step 3 (first_iteration/step3_2027.html).

Reads results/step3/ (step 23): the 2027 labels, the top likely suppliers per pair and the summary with the
filter backtest and link-model tests. Writes one self-contained file: data, styles and scripts inline, no
library, works offline. Same look as the feed page (step 14). Rerun after step 23 to refresh it."""
import json, pathlib
import pandas as pd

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


if __name__ == "__main__":
    keys, rows = build_rows()
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("__KEYS__", dump(keys)).replace("__ROWS__", dump(rows))
            .replace("__SUMMARY__", dump(summary())))
    OUT.write_text(html, encoding="utf-8")
    print(OUT, f"{len(rows)} rows, {len(html) / 1e6:.2f} MB")
