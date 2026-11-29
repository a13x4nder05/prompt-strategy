"""Building projects, step 6: render the results as one HTML page (results/demo.html, no <html>/<body> wrapper,
the Artifact publisher adds it). Reads poc_counts.json, train_metrics.json, fi_predictions.json, fi_chains.csv.
Usage: python 06_report_html.py"""
import html, json, pathlib
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
E = html.escape


def n(x):
    return f"{x:,.0f}".replace(",", " ")


def main():
    poc = json.loads((RES / "poc_counts.json").read_text())
    met = json.loads((RES / "train_metrics.json").read_text())
    pred = json.loads((RES / "fi_predictions.json").read_text())
    ch = pd.read_csv(RES / "fi_chains.csv").head(12)
    c, a, so = met["classifier"], met["aft"], poc["same_owner_0_48m"]
    ab = met["aft_building_works"]
    lift = c["precision_top1pct"] / c["test_pos_rate"]

    def proj_table(name, p):
        rows = []
        mx = max(r["p_tender_48m"] for r in p["groups"])
        for r in p["groups"]:
            hit = r["actual_notices"] > 0
            bar = f'<span class="bar" style="width:{100 * r["p_tender_48m"] / mx:.0f}%"></span>'
            rows.append(f'<tr><td><code>{r["group"]}</code> {E(r["name"])}</td><td class="num barcell">{bar}'
                        f'<span>{r["p_tender_48m"]:.3f}</span></td>'
                        f'<td class="num">{r["pred_date"][:7]}</td><td class="num">{r["actual_notices"]}</td>'
                        f'<td class="num">{r["actual_first"] or "–"}</td>'
                        f'<td class="num">{"" if r["actual_months_to_first"] is None else r["actual_months_to_first"]}</td>'
                        f'<td><span class="pill {"ok" if hit else "no"}">{"tendered" if hit else "none seen"}</span></td></tr>')
        return f'''<section class="proj"><h3>{E(name)}</h3>
<p class="meta">Construction start {p["start"]} · est. cost € {n(p["cost_eur"])} · {p["actual_medtech_notices_after_start"]} medtech notices by the buyer from start to 2023-08</p>
<div class="scroll"><table><thead><tr><th>CPV group</th><th>Model P(tender ≤ 48 m)</th><th>Predicted first</th><th>Actual notices</th><th>First</th><th>Months after start</th><th></th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></section>'''

    chain_rows = "".join(
        f'<tr><td>{E(r.org)}</td><td class="num">{r.design_n}</td><td class="num">{str(r.first_design)[:10] if pd.notna(r.first_design) else "–"}</td>'
        f'<td class="num">{r.construction_n}</td><td class="num">{str(r.first_construction)[:10] if pd.notna(r.first_construction) else "–"}</td>'
        f'<td class="num">{r.medtech_after_construction_n}</td><td class="num">€ {n(r.medtech_value_after_eur)}</td></tr>'
        for r in ch.itertuples())
    cat_rows = "".join(f'<tr><td>{E(k.title())}</td><td class="num">{n(v)}</td></tr>'
                       for k, v in poc["health_buildings_by_category"].items())
    cpv_rows = "".join(f'<tr><td><code>{k}</code></td><td class="num">{n(v)}</td></tr>' for k, v in list(poc["direct"]["by_cpv4"].items())[:8])
    grp_auc = "".join(f'<tr><td><code>{k}</code></td><td class="num">{v:.2f}</td></tr>' for k, v in c["auc_by_group"].items())

    page = f'''<title>Building-to-Tender Forecast</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=Archivo:wght@600;800&display=swap">
<style>
/* Layout: one reading column, blueprint-grid header band, tables as the main material */
:root {{ --bg:#f6f8f9; --surface:#ffffff; --fg:#14232b; --muted:#5a6b74; --line:#d5dee2; --accent:#0b6e7a; --accent-soft:#d8eef0;
  --ok:#2c7a3f; --ok-soft:#dcefe0; --no:#7a6a2c; --no-soft:#f1ecd6;
  --display:"Archivo", "Helvetica Neue", Arial, sans-serif; --body:"IBM Plex Sans", "Segoe UI", system-ui, sans-serif; --mono:"IBM Plex Mono", ui-monospace, Menlo, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#0f181c; --surface:#16232a; --fg:#e4edf0; --muted:#93a6ae; --line:#2a3b43; --accent:#5cc3cf; --accent-soft:#183a40;
  --ok:#7fd193; --ok-soft:#1d3a25; --no:#d6c27a; --no-soft:#3a3420; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#0f181c; --surface:#16232a; --fg:#e4edf0; --muted:#93a6ae; --line:#2a3b43; --accent:#5cc3cf; --accent-soft:#183a40;
  --ok:#7fd193; --ok-soft:#1d3a25; --no:#d6c27a; --no-soft:#3a3420; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.6 var(--body); }}
.wrap {{ max-width:960px; margin:0 auto; padding-block:0 4rem; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); display:grid; gap:2.5rem; }}
header.hero {{ margin-top:calc(-1 * env(safe-area-inset-top, 0px)); padding-top:calc(env(safe-area-inset-top, 0px) + 2.5rem); padding-bottom:2rem;
  background-color:var(--surface); background-image:linear-gradient(var(--line) 1px, transparent 1px), linear-gradient(90deg, var(--line) 1px, transparent 1px);
  background-size:24px 24px; border-bottom:1px solid var(--line); }}
header .inner {{ max-width:960px; margin:0 auto; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); display:grid; gap:.75rem; }}
.eyebrow {{ font:500 12px/1 var(--mono); letter-spacing:.08em; text-transform:uppercase; color:var(--accent); }}
h1 {{ font:800 clamp(28px, 5vw, 44px)/1.1 var(--display); margin:0; text-wrap:balance; max-width:20ch; }}
h2 {{ font:600 22px/1.25 var(--display); margin:0 0 .75rem; text-wrap:balance; }}
h3 {{ font:600 17px/1.3 var(--display); margin:0; }}
p {{ margin:0; max-width:68ch; }}
.lede {{ font-size:17px; color:var(--muted); max-width:62ch; background:var(--surface); }}
.chain {{ display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; font:500 13px/1 var(--mono); }}
.chain span {{ background:var(--accent-soft); color:var(--fg); padding:.45rem .6rem; border-radius:4px; }}
.chain i {{ font-style:normal; color:var(--muted); }}
.stats {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:1rem; }}
.stat {{ border-top:2px solid var(--accent); padding-top:.6rem; display:grid; gap:.15rem; min-width:0; }}
.stat b {{ font:800 28px/1.1 var(--display); font-variant-numeric:tabular-nums; }}
.stat small {{ color:var(--muted); font-size:13px; }}
section {{ display:grid; gap:.9rem; min-width:0; }}
.two {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:1.5rem; }}
.two > * {{ min-width:0; }}
.scroll {{ overflow-x:auto; background:var(--surface); border:1px solid var(--line); border-radius:6px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th, td {{ text-align:left; padding:.5rem .7rem; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ font:500 11px/1.3 var(--mono); text-transform:uppercase; letter-spacing:.06em; color:var(--muted); white-space:nowrap; }}
tr:last-child td {{ border-bottom:0; }}
.num {{ font-variant-numeric:tabular-nums; white-space:nowrap; }}
code {{ font:500 13px var(--mono); color:var(--accent); }}
.barcell {{ position:relative; min-width:140px; }}
.barcell .bar {{ position:absolute; left:.7rem; top:50%; height:8px; margin-top:-4px; max-width:calc(100% - 5rem); background:var(--accent); opacity:.35; border-radius:2px; }}
.barcell span:last-child {{ position:relative; float:right; }}
.pill {{ font:500 12px/1 var(--mono); padding:.3rem .5rem; border-radius:999px; white-space:nowrap; }}
.pill.ok {{ background:var(--ok-soft); color:var(--ok); }} .pill.no {{ background:var(--no-soft); color:var(--no); }}
.meta {{ color:var(--muted); font-size:13px; }}
.proj {{ gap:.5rem; }}
.note {{ border-left:3px solid var(--accent); padding:.2rem 0 .2rem 1rem; color:var(--muted); }}
ul {{ margin:0; padding-left:1.2rem; display:grid; gap:.35rem; max-width:70ch; }}
</style>
<header class="hero"><div class="inner">
<div class="eyebrow">PromptHack 05 · Viran challenge · new-demand model</div>
<h1>A hospital gets built. Which medtech tenders follow, and when?</h1>
<p class="lede">We learn the step from a public health building project to the separate medical-equipment tenders it triggers.
We train on Italy, where every contract carries its project code, and then point the model at Finnish hospital builds.</p>
<div class="chain"><span>Design · CPV 71</span><i>→</i><span>Construction · CPV 45 / 45215</span><i>→</i><span>Medtech tenders · CPV 331</span></div>
</div></header>
<main class="wrap">

<section><h2>Italy: the training ground</h2>
<p>OpenCUP lists every public investment project (CUP). ANAC's register links each contract (CIG) to its CUP.
We scanned all 26.9 million CUPs, kept the health projects, and joined them to the medtech contracts from 2018 on.</p>
<div class="stats">
<div class="stat"><b>{n(poc["by_kind"]["health_building"])}</b><small>health building projects (sector 05/30)</small></div>
<div class="stat"><b>{n(poc["direct"]["medtech_contracts"])}</b><small>medtech contracts carrying a health project's CUP</small></div>
<div class="stat"><b>{n(poc["direct"]["projects"])}</b><small>projects with directly linked medtech tenders</small></div>
<div class="stat"><b>{so["lag_months_quartiles_all_pairs"]["0.5"]:.0f} m</b><small>median lag, works start → same-owner medtech contract (IQR {so["lag_months_quartiles_all_pairs"]["0.25"]:.0f}–{so["lag_months_quartiles_all_pairs"]["0.75"]:.0f} m)</small></div>
</div>
<div class="two">
<div><h3>Health buildings by category</h3><div class="scroll"><table><thead><tr><th>Category</th><th>Projects</th></tr></thead><tbody>{cat_rows}</tbody></table></div></div>
<div><h3>Linked medtech contracts by CPV group</h3><div class="scroll"><table><thead><tr><th>CPV group</th><th>Contracts</th></tr></thead><tbody>{cpv_rows}</tbody></table></div></div>
</div></section>

<section><h2>The model</h2>
<p>Each row is one project and one of 11 medtech CPV groups. An XGBoost classifier predicts whether the project gets its own tender
in that group within 48 months. A second XGBoost model (survival:aft) predicts how many months until that tender. Features: project
type, nature, category, funding, cost, year, owner type, and keyword flags from the project description (ICU, operating theatre, radiology,
Casa della Comunità…). Time split: projects from 2018–2020 for training, 2021–2022 for testing.</p>
<div class="stats">
<div class="stat"><b>{c["auc"]:.2f}</b><small>test ROC AUC, {n(c["test_rows"])} project × group rows</small></div>
<div class="stat"><b>{c["precision_top1pct"]:.0%}</b><small>precision in the top 1% of scores, {lift:.0f}× the {c["test_pos_rate"]:.1%} base rate</small></div>
<div class="stat"><b>{ab["median_abs_err_months"]:.0f} m</b><small>timing error for building works (median abs., 2022+ projects); baseline {ab["baseline_train_median_abs_err_months"]:.0f} m</small></div>
</div>
<div class="two">
<div><h3>Test AUC by CPV group</h3><div class="scroll"><table><thead><tr><th>Group</th><th>AUC</th></tr></thead><tbody>{grp_auc}</tbody></table></div></div>
<div class="note"><p>Timing is the hard part. For public-works projects, the first linked medtech tender comes a median of {ab["train_lag_quartiles"]["0.5"]:.0f} months
after the project code is issued (IQR {ab["train_lag_quartiles"]["0.25"]:.0f}–{ab["train_lag_quartiles"]["0.75"]:.0f} months). The works-only timing model beats a constant guess
({ab["median_abs_err_months"]:.0f} vs {ab["baseline_train_median_abs_err_months"]:.0f} months median error, Spearman {ab["spearman"]:.2f}). It is still coarse, and the per-bed equipment rules should sharpen it.</p></div>
</div></section>

<section><h2>Finland: backtest on two hospital builds</h2>
<p>The Italy-trained model was applied to Assi (Hämeenlinna, opened 2026) and Uusi Tays (Tampere). The Finnish projects were mapped to OpenCUP features:
new construction of a hospital, regional funding, health-authority owner. Their predictions sit next to the medtech notices each buyer actually
published in Hilma after construction started.</p>
{"".join(proj_table(k, v) for k, v in pred.items())}
<p class="note">Assi: imaging, the group the model ranks first, is also where the buyer tendered first and most (31 notices). Caveats: Hilma's search index used here
stops at 2023-08-31 (later eForms notices are not in it), and a buyer's notices include routine buying that the new building did not cause.</p>
</section>

<section><h2>Finnish demo chains in Hilma</h2>
<p>Health buyers in all {n(105736)} Hilma notices from 2017 to 2023-08 that show design (CPV 71) and construction (CPV 45) of a health building,
followed by medtech notices (CPV 331).</p>
<div class="scroll"><table><thead><tr><th>Buyer</th><th>Design</th><th>First</th><th>Construction</th><th>First</th><th>Medtech after</th><th>Medtech est. value</th></tr></thead>
<tbody>{chain_rows}</tbody></table></div>
</section>

<section><h2>What's next</h2>
<ul>
<li>Add the required equipment lists from Italian law (DPR 14/1/1997, DM 77/2022, the DGR 327/04 per-bed ICU counts) as features alongside units and beds.</li>
<li>Start the timing clock at the first works contract instead of the project code, and add bed and unit counts.</li>
<li>Pull Hilma's eForms notices (2023-09 onward) to close the Assi and Uusi Tays backtest up to opening.</li>
</ul></section>
</main>'''
    (RES / "demo.html").write_text(page, encoding="utf-8")
    print("wrote", RES / "demo.html")


if __name__ == "__main__":
    main()
