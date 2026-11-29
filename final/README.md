# Medtech tender foresight: finished version

**Which European hospital will publish which medtech call, when, and what it will ask for — with the dated public notice that tipped us off.**

PromptHack 05, Viran challenge "Win before the tender drops". Submitted 29 Nov 2026.
Built along the team whiteboard *Tender Foresight Pipeline* (steps 1–6). Every number below is read from a results file by [`build_final.py`](build_final.py) into [`results/metrics.json`](results/metrics.json); none is typed by hand.

---

## 1. Does the first iteration bring value? Verdict

**Yes, in three concrete places. No, in two places we tested honestly.**

### Where it adds value

| What | Result | Against |
|---|---|---|
| **Early warnings on quiet pairs** (buyer × CPV group with no call in 12 months: the calls nobody is watching) | 25 alerts a month, 3-month horizon: **47% become a real call** (118 of 250), 88% cite a dated TED notice, median **30 days** before the call, evidence median **108 days** before it | 3% base rate in the same pool: **15× lift** |
| **Call forecast per buyer × CPV group**, 12 months, held-out 2025 | AUC 0.88, average precision 0.72 | "who bought most" baseline: 0.81 / 0.60 |
| Same, **quiet pairs only** | AUC 0.81, AP 0.35 | baseline 0.65 / 0.16 (2× the precision) |
| **Deal type 2: a known buyer opens a CPV group it never bought** | precision **0.30** in the top 500 a quarter, AUC 0.85 | 1.9% base rate; country-popularity baseline 0.03 |
| **Predicted call brief** (procedure, lots, criteria, value, timeline, every line sourced) | Beats the country baseline on 10 of 12 fields where the buyer called in the group before (e.g. price-only award 81% vs 72%) | backtested on ~12,000 real calls |

These answer the three judging criteria directly: a **dated signal X before call Y** (section 2), an **explanation per alert** (the notice and the feature family behind it), and a **supplier use** (brief + likely competitors, section 4).

### Where it does not

- **On the challenge sample itself the model is no better than the frequency baseline** (AUC 0.64 vs 0.64; national-only calls 0.58). The ceiling is low: even scoring with what TED shows actually happened reaches only 0.77, because the sample covers each buyer's calls only partly. A third of the sample's calls come from buyers or categories with no TED history at all.
- **"Signal B" adds almost nothing.** Regional health statistics, cohesion and RRF funds, COCIR equipment age, EUDAMED, elections, fiscal quarter and MDR deadlines were all tested against placebo features. The best family (PINs and market consultations) lifts quiet-pair AP by under 0.005. The buying clock — the buyer's own history — carries the signal. Of Hannes's signals only the regional cascade (same-group calls nearby in the last 3–12 months) beats its placebo, by +0.002–0.004 AP.
- **Supplier matching (step 4) is modest**: precision@10 0.16 against a 0.04 base rate and 0.10 for a history baseline. Useful as a shortlist, not a forecast of the winner. Incumbents keep the next award only ~25% of the time, so the market is more open than it looks.

**What to tell Viran:** the product is not "a better probability for big buyers everyone already watches". It is a **ranked monthly list of quiet buyers about to call, each with the notice that says so, and a draft of what the call will look like.** More macro data will not move it; reading PIN, plan and national-portal text will.

---

## 2. Dated proof: signal on date X, call on date Y

From the out-of-sample alert backtest (cutoffs Dec 2025 – Oct 2026; the model never saw the outcome). Full list with URLs: [`results/dated_cases_backtest.jsonl`](results/dated_cases_backtest.jsonl). These are hits chosen to show the mechanism; overall, 47% of alerts hit.

| Buyer | Signal (date X) | Flagged | Call published (date Y) | Lead from flag |
|---|---|---|---|---|
| Semmelweis University (HU), implants 3318 | Award notice states the ear-implant contract ends (8 Jan 2026) | 1 Sep 2026, p = 0.49 | 19 Nov 2026 *Fülimplantátum rendszerek beszerzése* (same title) | 79 days |
| Region Hovedstaden (DK), surgical 3316 | Hearing PIN *Minimal invasiv kirurgi og staplere* (1 Jun 2026) | 1 Jul 2026, p = 0.60 | 21 Aug 2026 *Minimal Invasiv Kirurgi og Staplere* | 51 days |
| Nemocnice Jihlava (CZ), 3310 | PIN *Revitalizace operačních sálů* (19 Jan 2026) | 1 Feb 2026, p = 0.58 | 17 Apr 2026, same title | 75 days |
| Oslo University Hospital (NO), 3319 | PIN 77433 *Patient monitoring fleet replacement – requirement spec* (9 Dec 2025) | 1 Jan 2026, p = 0.62 | 17 Feb 2026, project 77433 call | 47 days |
| Centrum Leczenia Oparzeń, burns centre (PL), 3314 | Dressings contract end 3 Apr 2026 | 1 Jul 2026, p = 0.46 | 1 Sep 2026 *Sukcesywna dostawa materiałów opatrunkowych* (same title) | 62 days |

---

## 3. The pipeline (whiteboard steps 1–6)

All code, data and results of the pipeline are in [`first_iteration/`](first_iteration/) inside this folder, run through one entry point, `final/first_iteration/run.py` (`--list` shows the stages).

| Whiteboard step | Module | What it produces |
|---|---|---|
| 1 Gather and parse | `pull_ted.py`, `pull_sources.py`, `panel.py` | 485,700 TED medtech notices 2016–26 (eForms re-versions removed: they were a third of 2024–26 "calls"), OpenTender national tenders (30 countries), EUDAMED, RRF, COCIR, Eurostat. Panel: buyer × CPV group × quarter, UK dropped |
| 2 Signal A + B | `call_model.py`, `feed.py` + `third-iteration/forecast/` | Probability of a call in 1, 3, 6, 12 months and the likely month, per buyer × CPV group. Uses the third-iteration LightGBM forecaster where it scores the pair, iteration 1's XGBoost otherwise |
| 3 Filter, match, incumbents | `incumbents.py`, `deals.py` | Board filters as flags (each backtested; none earned the right to drop rows), buyer–supplier link model on 1.2 M awards, deal types 1–3 |
| 4 Match outstanding tenders | `match.py` | Top suppliers per tender (features + XGBoost in place of LLM agents) |
| 5 TenderKG output | `graph.py` | Graph of 9,423 predicted 2027 tenders, buyers, companies, signals and the notices behind them (Neo4j export); feed per company with competitors |
| 6 Predict the call | `brief.py` | Sourced call brief per tender (template, no LLM key available) |
| Output | `dashboard/` | React dashboard: Opportunities · Map · Graph · Company · Method |

---

## 4. How a supplier uses it

1. Open the month's **early warnings** filtered to its CPV groups and countries.
2. For each, read *why* (the PIN, the expiring contract, the buying cycle) and the **call brief**: likely lots, award criteria and price weight, value range, timeline.
3. See the **incumbent and likely competitors**; with ~56% single-bid history on probable pairs, being prepared early often means being the only bidder.
4. Talk to the buyer during the market consultation, while the specification is still open.

---

## 5. Run it

```bash
.venv/bin/python final/smoke_test.py
```

```bash
.venv/bin/python final/smoke_test.py --run
```

The first checks packages, the 33 stages, every key output and its columns, and that the numbers here still match their sources; `--run` also reruns the call feed with the forecaster (~4 minutes). Rebuild this folder's results after a pipeline run:

```bash
.venv/bin/python final/build_final.py
```

Dashboard: a ready-built copy with its data is in [`dashboard/`](dashboard/). Serve it (no install needed) and open http://127.0.0.1:8790:

```bash
python3 -m http.server 8790 --bind 127.0.0.1 --directory final/dashboard
```

To rebuild it after a pipeline run (from the repository root):

```bash
cd final/first_iteration && ../../.venv/bin/python run.py dashboard_data && cd dashboard && npm install && npx vite build --outDir ../../dashboard --emptyOutDir
```

For development, `npm run dev` in `final/first_iteration/dashboard/` serves it at http://127.0.0.1:5178. Details in [`first_iteration/dashboard/README.md`](first_iteration/dashboard/README.md).

| View | What it shows |
|---|---|
| **Opportunities** | Every predicted 2027 call by deal type, with filters, charts and a sortable table. The detail panel shows why the call is expected (signals with their TED notices), the drafted call brief, and the competition |
| **Map** | One pin per buyer at its postal address: 2,473 of 2,786 buyers at a street address or postcode, from TED and geocoded with OpenStreetMap |
| **Graph** | An overview of countries → buyers → deals. For any call, buyer or company: evidence → signals → call → buyer → suppliers |
| **Company view** | A supplier's own renewals to defend, the calls it fits, and the competitors it meets |
| **Method & accuracy** | Deal-type definitions, model scores, and the call-brief backtest |

The committed 2027 feeds were scored with the third-iteration forecaster, whose monthly training panel (`third-iteration/data/`) is not in git. Without it, `build_feed` still runs and falls back to the iteration-1 model (12-month AUC 0.883 against the forecaster's 0.885 on the same rows), and it prints that it did.

Extra packages beyond pandas/scikit-learn: `xgboost`, `lightgbm`, `statsmodels`, `scipy`, `rapidfuzz`, `pyarrow` (macOS: `brew install libomp`).

---

## 6. Files in this folder

| File | What |
|---|---|
| `results/metrics.json` | Every headline number, read from the pipeline's own summaries |
| `results/feed_2027_top500.csv` | The 500 highest-scoring 2027 calls: probability, window, evidence, stage, incumbent |
| `results/early_warnings_2027_top300.csv` | Quiet pairs likely to call in 2027 |
| `results/deals_2027_top100_per_type.csv` | Deal types 1 (open renewal), 2 (new category at a known buyer), 3 (new buyer) |
| `results/call_briefs_2027_sample.jsonl` | 50 predicted call briefs with sources |
| `results/dated_cases_backtest.jsonl` | 110 backtest alerts with the dated notices and the call that followed (or not) |
| `dashboard/` | The dashboard, built with its data (open with the command in section 5) |
| `results/full/call_briefs_2027.jsonl.gz`, `.csv.gz` | **Every predicted call brief** (procedure, lots, CPV, award and selection criteria, value, contract, timeline, regulation), each line with its source notices |
| `results/full/predicted_tenders_2027.csv.gz` | Every predicted 2027 tender: deal type, window, chances, incumbent, signals, evidence URLs, likely bidders and winners |
| `results/full/deals_2027.csv` | All deals of types 1–3 (open renewal, new category, new buyer) |
| `results/full/company_feed_2027.csv.gz` | The feed per company: opportunities and own renewals, competitors, brief summary |
| `results/full/supplier_matches_2027.csv.gz` | Step 4: best-fitting suppliers per tender, with reasons |
| `results/full/call_brief_backtest.csv` | Call brief against the country baseline, per field and subset |
| `results/full/knowledge_graph_neo4j.zip` | The step 5 knowledge graph as Neo4j bulk-import CSVs (command in `IMPORT.txt`) |
| `smoke_test.py`, `build_final.py` | Checks and rebuild |

Deeper write-ups in [`first_iteration/`](first_iteration/): `README.md`, `SPEC.md`, `REVIEW.md`, `QUIET_PAIRS.md`, `STEPS_5_6.md`, `HANNES_SIGNALS.md`.

## 7. Limits

- National-only tenders are seen only where OpenTender has portal data (strong for IT, PT, ES, PL; nothing for the Nordics, DE, Benelux) and end in 2024.
- Buyer identity is name-based before eForms (about 13% renames split a buyer's history).
- OpenTender is CC BY-NC-SA: fine for the hackathon, needs a licence for a product.
- Step 6 is a sourced template, not LLM wording; step 4 replaces the board's LLM agents with a gradient-boosted ranker.
- Thresholds (0.5 probable, 0.5 incumbent) are the board's guesses, not cost-based.
