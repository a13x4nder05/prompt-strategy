# First iteration: specification

*Medtech tender foresight, iteration 1. Written 28 Nov 2026 from the code (steps 1–25, now the stages of `pipeline/`, run with `run.py`) and the results in `results/`. This file says what the pipeline does and how. [README.md](README.md) and [QUIET_PAIRS.md](QUIET_PAIRS.md) hold the findings in more depth. Guesses are marked **(guess)**.*

---

## 1. Purpose

Spot demand for medical technology in European public procurement **before the call for tender is published**, so a supplier can prepare early. This follows Viran's brief ("win before the tender drops") and the team's "Tender Foresight Pipeline" whiteboard.

The iteration answers three questions:

1. **Which data predicts medtech calls?** Compare the tendering history itself (signal **A**, "the buying clock") with other data (signal **B**: other notice types, regional health and economic statistics, EU funds, institution activity).
2. **Who will publish which call, and when?** Give a probability and an expected window per buyer × CPV group.
3. **Which calls does nobody expect?** Find the "quiet pairs" that have not called for a year but probably will.

### Outcomes

| Output | Where |
|---|---|
| 2027 call feed: probability, window, evidence, incumbent, stage | `results/buyer_level/feed_2027_*.csv`, `feed_2027.html` |
| 2027 step-3 labels: filters, likely suppliers, incumbent, stage (whiteboard step 3) | `results/step3/step3_*.csv`, `step3_2027.html` |
| 2027 quiet-pair list with institution signals | `results/buyer_level/quiet_pairs_2027.csv`, `quiet_pairs_2027.html` |
| Evidence on which signal families help | `results/**/model_summary.json`, ablation and importance files |
| 2027 region-level outlook (first version) | `results/outlook_2027_by_region.csv` |
| 2027 supplier matches (whiteboard step 4) | `results/step4/` (see REVIEW.md) |
| Knowledge graph and feed per company (whiteboard step 5) | `results/step5/`, `foresight_2027.html` (see STEPS_5_6.md) |
| Predicted call briefs and their backtest (whiteboard step 6) | `results/step6/`, `foresight_2027.html` (see STEPS_5_6.md) |

### Not in scope

- An LLM drafting step: step 6 writes briefs from a template with sources (no LLM key was available).
- Text models on PINs, plans or tender documents (step 6 reads documents only for a few requirement keywords).
- National portals beyond the challenge sample (TED only for training).

---

## 2. Terms

| Term | Definition |
|---|---|
| **Medtech** | A notice with any CPV code starting `331` or equal to `33000000`. |
| **CPV group (`cpv4`)** | The first 4 digits of a medtech CPV code (`3310`–`3319`), or `3300` for `33000000`. A notice with several groups counts in each one. |
| **Call** | A TED notice whose `notice-type` starts with `cn-` (contract notice). |
| **Award** | `notice-type` starts with `can-standard` or `can-social`. |
| **PIN** | `notice-type` starts with `pin` (prior information, market consultation). |
| **Change** | `notice-type` is `corr` (corrigendum) or `can-modif` (modification). |
| **Direct** | `notice-type` is `veat` (voluntary ex-ante transparency, a direct award). |
| **Buyer** | `country ISO2 + "|" + normalised buyer name`. Normalising means: unescape HTML, strip accents (NFKD), lower case, replace every non-alphanumeric run with a space. Pre-eForms notices have no buyer id, so name is the key. |
| **Pair** | `buyer + "#" + cpv4`. |
| **Cutoff** | The date a prediction is made. Every feature uses only notices published **strictly before** it. |
| **Quiet pair** | A pair with no call in the 12 months before the cutoff (`A_calls_1y == 0`). |
| **Silent buyer** | A buyer with no medtech call in any group in the 12 months before the cutoff (`A_buyer_calls_12m == 0`). |
| **Incumbent** | The supplier that won most of a pair's earlier awards. |
| **eForms era** | TED notices from about Nov 2023. Only these carry lot contract dates, winners, bid counts and EU-funds flags. |

---

## 3. Data sources

All sources are public and need no key. **No contact details (names of officers, e-mails, phones) are kept anywhere**, as the challenge dataset's terms require.

| Source | Used by | What | Period |
|---|---|---|---|
| TED Search API v3 (`api.ted.europa.eu/v3/notices/search`) | steps 1, 6, 10 | Notices, see §4 | Nov 2016 – Nov 2026 |
| Eurostat dissemination API | step 2 | Regional health capacity, demography, economy; country imaging base and spending | latest available |
| EU cohesion open data (`cohesiondata.ec.europa.eu`, datasets `7twf-r3rc`, `hgyj-gyin`) | step 2 | 2021–27 health infrastructure, equipment, mobile and digital investment | 2021–27 |
| World Bank API | step 2 | Country fallbacks (NO, CH, GB, IS) | latest available |
| Challenge sample `data/win-before-the-tender-drops/data/notices.parquet` (Viran, PromptHack 05) | steps 5, 9 | 28,524 notices from TED and 90 national portals, used **only for checking**, never for training | 2026 |

TED's search only returns CPV-coded notices from Nov 2016, so every history starts there.

---

## 4. Pipeline

Run the stages with `python run.py <stage>` (list: `python run.py --list`), in the order listed; each reads the outputs of earlier stages. The step numbers below are the old script numbers; the table in README "Code layout" maps each to its stage.

```
           first version (region × year)                    refinement (buyer × CPV × quarter)
01 pull TED CPV 33* ─┐                            06 pull TED medtech with buyer + eForms ─┐
02 pull B sources ───┼─► 03 region panel ─► 04 relevance ─► 05 outlook      │
                     │          └──────────── regional B (Br) ──────────► 07 buyer panel ─► 08 buyer model
                     │                                                         │
                     │                                                         └─► 09 incumbents + challenge check + 2027 feed ─► 14 feed page
                     │                                                                                 └─► 23 whiteboard step 3: filters, link model, stages ─► 24 step-3 page
                     │                                                                                 │
10 pull TED institution notices ─► 11 quiet-pair profile ─► 12 institution features ─► 13 test ──► 15 quiet-pairs page
```

### 4.1 First version: region × year (steps 1–5)

| Step | Script | Input | Output | Runtime |
|---|---|---|---|---|
| 1 | `pull_ted.pull_ted_history` | TED API, query `classification-cpv=33*`, month by month | `data_raw/ted/ted_cpv33_YYYYMM.jsonl` (804,573 notices) | ~25 min |
| 2 | `02_pull_B_sources.py` | Eurostat, cohesion, World Bank (Eurostat via `eurostat.py`, cached in `data_raw/eurostat/`) | `data/B_long.parquet` (`geo, year, feature, value`; 109,474 rows, 51 series) | minutes |
| 3 | `region.build_region_panel` | steps 1, 2 | `data/panel_region_year.parquet` (3,470 rows = 347 NUTS2 × 2017–2026), `data/ted_notices_slim.parquet` | minutes |
| 4 | `region.region_relevance` (`SPLIT=late` or `early`) | step 3 | `results/` (late) or `results/split_early/` | minutes |
| 5 | `region.region_outlook` | steps 3, 4, challenge sample | `results/challenge_2026_rank_check.csv`, `results/outlook_2027_by_region.csv` | minutes |

**Step 3, panel.**
- Region = first NUTS code (≥ 4 chars, not an ISO3 country) in `place-of-performance`, cut to NUTS2. `GR→EL`, `UK→GB`.
- Target `calls_med` = medtech calls in region and year.
- A features: calls lagged 1–3 years, their mean, trend (lag1 − lag2), expanding historical mean of calls and awards, awards lagged 1 and 4–7 years (replacement cycle), PINs, direct awards, changes, pharma calls (CPV `336*`) and distinct buyers, all lagged 1 year.
- B features: for each series, the NUTS2 value if present, else the country value, **as of year t − 2** (no look-ahead; statistics come out about 2 years late). Plus a 3-year relative change for each (`_chg3y`), except cohesion. Cohesion money missing → 0, and per-capita versions are added.

**Step 4, relevance.**
- Regions with ≥ 5 medtech calls in total. Target `log1p(calls_med)`.
- Splits: **late** train 2021–23, test 2024–25 (main); **early** train 2019–21, test 2022–23 (pre-eForms check).
- B columns kept if > 30% coverage and > 5 distinct values in both train and test.
- Model: `HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)`, averaged over 5 seeds.
- Compared: A only, A + placebo (5 random region-constant columns), B only, A + B.
- Also: out-of-time A-model residual, mutual information of each B feature with target and residual, permutation importance (R²), B-on-residual model, PCA on standardised B, ablation by source family (capacity, demography and health, economy and fiscal, imaging base, public spending, EU cohesion), and **surge AUC** (surge = calls ≥ 3 and > 1.5 × mean of the last 3 years).

**Step 5, check and outlook.** Train on 2021–25, predict 2026, Spearman-rank against the challenge sample's 2026 medtech calls per NUTS2. 2026 TED counts are scaled by 12/11 (pulled to end of November). The 2027 outlook rebuilds the lag features for 2027 and sets it beside the challenge data's own contract ends in 2026–28.

### 4.2 Refinement: buyer × CPV group × quarter (steps 6–9)

| Step | Script | Input | Output | Runtime |
|---|---|---|---|---|
| 6 | `pull_ted.pull_ted_buyers` | TED API, query `classification-cpv=331* OR classification-cpv=33000000` | `data_raw/ted_buyer/ted_med_YYYYMM.jsonl` | ~1 h (3 threads, TED rate limit) |
| 7 | `panel.build_panel` | step 6, `panel_region_year.parquet`, `results/B_feature_relevance.csv` | `data/ted_buyer_notices.parquet` (490,316 notices), `data/panel_buyer_cpv_quarter.parquet` (1,044,452 rows × 69 cols) | ~4 min |
| 8 | `call_model.evaluate_call_model` (`SPLITS=main,early`) | step 7 | `results/buyer_level/model_summary.json`, `feature_importance*.{csv,png}`, `family_ablation.csv`, same under `split_early/` | ~30 min |
| 9 | `feed.build_feed` | steps 7, 8, challenge sample | feeds (§6), adds `incumbent_model`, `challenge_check`, `feed_*` to `model_summary.json` | ~10 min |

**Step 6, fields pulled.** `publication-number, publication-date, notice-type, notice-subtype, procedure-type, buyer-name, buyer-identifier, buyer-country, place-of-performance, classification-cpv, title-proc, contract-duration-start-date-lot, contract-duration-end-date-lot, duration-period-value-lot, duration-period-unit-lot, renewal-maximum-lot, framework-agreement-lot, contract-conclusion-date, winner-name, winner-identifier, winner-country, received-submissions-type-code, received-submissions-type-val, tender-value, tender-value-cur, eu-funds-programme-lot`. Multilingual names keep the first language. Pagination uses `ITERATION` mode, 250 per page; 429 → wait 1.5 s and retry, other errors back off up to 30 s, 40 attempts. A `YYYYMM.done` file marks a finished month, so the pull can resume.

#### Step 7, the panel

- **Notices:** dropped if they have no medtech group, no buyer name or no date; de-duplicated on publication number.
- **Buyer region:** the buyer's most common NUTS2 over all its notices.
- **Contract end per lot (eForms only):** the explicit end date; else start date (or conclusion date, or publication date) + duration (DAY 1, WEEK 7, MONTH 30.44, YEAR 365.25 days), kept if under 12 years.
- **Single bid:** share of lots with `tenders == 1` in `received-submissions-*`.
- **Rows:** one per pair and cutoff, for pairs with any notice in the 6 years before the cutoff.
- **Cutoffs:** the first day of each quarter, 2018-01-01 to 2026-10-01, plus **2026-12-01** for the live 2027 outlook.
- **Targets:** `y6` / `y12` = 1 if the pair has a call published in `[cutoff, cutoff + 182 days)` / `[cutoff, cutoff + 365 days)`.

**Features.** The prefix names the family. Months are days / 30.44.

| Feature | Family | Definition |
|---|---|---|
| `A_calls_1y`, `A_calls_3y`, `A_calls_all` | A | Pair calls in the last 12, 36 months, ever |
| `A_awards_3y` | A | Pair awards in the last 36 months |
| `A_calls_ann2..5` | A | Pair calls 18–30, 30–42, 42–54, 54–66 months ago (contract anniversaries) |
| `A_months_since_call`, `_award`, `_any` | A | Months since the pair's last call, award, any notice |
| `A_median_gap` | A | Median months between the pair's calls (gaps ≤ 1 month ignored: lots or re-posts) |
| `A_dueness`, `A_due_in_months` | A | months since call ÷ median gap; median gap − months since call |
| `A_contract_ends_known` | A | Lot end dates known for the pair (eForms) |
| `A_months_to_contract_end` | A | Months to the earliest end date that is ≥ cutoff − 90 days |
| `A_contract_ends_next12` | A | End dates in the next 12 months |
| `A_buyer_calls_12m` | A | Buyer's medtech calls in any group, last 12 months |
| `A_buyer_groups_active` | A | Buyer's number of pairs in the panel at the cutoff |
| `A_imaging_7_10y` | A | Buyer's imaging (`3311`) calls or awards 84–120 months ago |
| `A_country`, `A_cpv4`, `A_quarter` | A | Categorical country and group; quarter of cutoff |
| `Bd_pins_12m`, `Bd_pins_any`, `Bd_months_since_pin` | Bd | Pair PINs and consultations |
| `Bd_buyer_pins_12m` | Bd | Buyer PINs in any group, last 12 months |
| `Bd_changes_12m` | Bd | Pair corrigenda and modifications, last 12 months |
| `Bd_direct_12m`, `Bd_direct_any` | Bd | Pair direct awards (VEAT) |
| `Bd_single_bid_rate` | Bd | Mean single-bid share over the pair's awards |
| `Bd_eu_funds_any` | Bd | Any pair notice with an EU-funds programme |
| `Bd_framework_last` | Bd | The pair's last notice used a framework agreement |
| `Br_region_calls_lag1`, `Br_region_calls_trend` | Br | From the region panel, by the buyer's NUTS2 and cutoff year |
| `Br_*` (up to 15) | Br | Top-ranked step 4 B features from the imaging, economy and fiscal families (spending family excluded), as of t − 2 |
| `Br_cohesion_*` | Br | All EU cohesion health columns, totals and per capita |

Models use `Br_*` columns only where coverage is > 30%.

#### Step 8, the call model

- **Model:** `HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype")`. Columns with no values in training (e.g. contract ends before eForms) are dropped per fit. `A` and `A + Bd + Br` average seeds 0, 1, 2; the others use seed 0.
- **Feature sets:** frequency baseline (no model: rank by `A_calls_3y`, then by recency), `A`, `A + placebo` (5 random pair-constant columns), `A + Bd`, `A + Br`, `A + Bd + Br`.
- **Splits** (by cutoff; every training window's target closes before the test starts):

  | Split | Target | Train cutoffs | Test cutoffs |
  |---|---|---|---|
  | main | y12 | 2019-01 … 2024-01 | 2025-01 … 2025-10 |
  | main | y6 | 2019-01 … 2024-07 | 2025-01 … 2026-04 |
  | early | y12 | 2019-01 … 2021-01 | 2022-01 … 2022-10 |
  | early | y6 | 2019-01 … 2021-04 | 2022-01 … 2022-07 |

- **Metrics**, on all rows and again on quiet pairs only: ROC AUC, average precision, precision and recall in the top **K = 1,000** pairs per cutoff, base rate.
- **Coverage:** share of distinct pairs with a call in the test window that already had a panel row at the cutoff.
- **Ablation (y12 only):** A plus one family at a time (PINs; modifications and direct awards; single bids, EU funds, framework; regional prior), and A without contract-end fields. Gains are reported over A and over the placebo.
- **Importance:** permutation importance (average precision, 5 repeats) of the full model on up to 150,000 test rows.

#### Step 9, incumbents, challenge check and feed

**(a) Incumbent model** (after the OECD OPSI Greece approach).
- Award table: eForms awards with winner names. Supplier = normalised name with legal forms removed (`sp z o o`, `gmbh`, `srl`, `ab`, `ltd`, …).
- One row per award in a pair that had an earlier award. Label: does the pair's incumbent win again?
- Features (all "before t", from a time-indexed buyer-supplier graph): incumbent's earlier wins and share in the pair, pair awards and distinct suppliers, incumbent's wins at the buyer in any group, buyer's supplier count, supplier's buyer count (preferential attachment), months since the incumbent's last win, pair single-bid rate.
- Train awards before 2025-09-01, test from then. Baseline: the incumbent's share alone. The final model refits on all rows and scores the current incumbent of every pair at 2026-12-01 → `p_incumbent_keeps`.

**(b) Challenge check.**
- Cutoff 2026-04-01, y6 model trained on cutoffs 2019-01 … 2025-10 (seeds 0–2).
- Challenge `competition` notices with a medtech group are keyed the same way (country + normalised name + group).
- Scored on pairs of buyers that appear in the challenge sample, against its calls in 2026-04 … 2026-09.
- Reports: AUC, average precision, top-100 precision, frequency-baseline AUC, a ceiling (scoring with TED's own `y6`), model-versus-TED AUC on the same pairs, AUC on national-only calls, and the share of challenge calls from known pairs (TED and national separately).

**(c) 2027 feed**, cutoff **2026-12-01**.
- `p_call_12m` trained on cutoffs ≤ 2025-11-01; `p_call_6m` on cutoffs ≤ 2026-05-01. Both use `A + Bd + Br` and average seeds 0–2.
- **Expected window** (rules, not a model):
  1. If the contract ends in −3 … +15 months: from max(end − 9 months, cutoff) to max(end − 3 months, cutoff + 3 months). This assumes a re-tender 3–9 months before expiry (industry guidance).
  2. Else if a usual interval exists: due date = cutoff + max(`A_due_in_months`, 0); the window is ±3 months around it, starting no earlier than the cutoff.
  3. Else "within 12 months".
- **Evidence** (plain text, joined by `;`): contract end; the buying interval (if ≥ 2 calls); PINs in 12 months; ≥ 2 modifications in 12 months; a direct award in 12 months; imaging 7–10 years ago (group `3311` only); EU-funded notices.
- **Stage:**
  - `p_call_12m < 0.5` → **below threshold** (dropped)
  - else `p_incumbent_keeps ≥ 0.5` → **incumbent renewal** (reported only)
  - else → **outstanding** (passed to supplier matching, not built)
- **Opportunity score** = `p_call_12m × (1 − p_incumbent_keeps)`. A pair with no incumbent uses the mean `p_incumbent_keeps`. Feeds are sorted by it.
- **Early warning** = quiet pair, `p_call_12m ≥ 0.3`, and not an incumbent renewal. It can therefore include pairs below the 0.5 call threshold.

### 4.3 Quiet-pairs study (steps 10–13)

| Step | Script | Input | Output |
|---|---|---|---|
| 10 | `pull_ted.pull_ted_institutions` | TED API, query `classification-cpv=45215* OR 50421* OR 48814*` | `data_raw/ted_inst/ted_inst_YYYYMM.jsonl` (59,772 notices), `data_raw/ted_inst_pull.log` |
| 11 | `call_model.profile_quiet_pairs` | step 7 | `results/quiet_pairs/profile_{buyer_state,buyer_type,country,cpv4,history,silence}.csv`, `test_predictions.parquet` |
| 12 | `panel.build_institution_features` | steps 7, 10, 11 | `data/panel_institution.parquet` (1,044,452 rows × 17 cols) |
| 13 | `call_model.test_institution_signals` | steps 7, 12 | `results/quiet_pairs/institution_test.csv`, `institution_test.log` |

**Step 10** pulls three CPV families that plausibly come *before* a medtech call by the same buyer, plus TED's `buyer-legal-type` and `main-activity`:
- `45215*`: building health facilities
- `50421*`: repair and maintenance of medical equipment
- `48814*`: medical information systems

**Step 11** profiles the 2025 test (main split, y12, full model) by buyer state, buyer type, country, CPV group, pair history and length of silence. **Buyer type** is read from the buyer name with multilingual regex patterns; the first match wins, in this order: central purchasing, university hospital, defence or ministry, regional health authority, hospital, municipality, university or research, otherwise "other".

**Step 12, institution features (`I_`).** Matched to panel buyers by the same buyer key, before each cutoff:

| Feature | Definition |
|---|---|
| `I_build_calls`, `I_build_awards`, `I_build_months_since` | 45215* in the last 36 months; months since the last |
| `I_maint_calls`, `I_maint_awards`, `I_maint_months_since` | 50421* in the last 24 months; months since the last |
| `I_maint_ends_next12` | Maintenance contracts (eForms) ending in the next 12 months |
| `I_it_calls`, `I_it_awards`, `I_it_months_since` | 48814* in the last 24 months; months since the last |
| `I_eu_funds` | Any of these notices in the last 36 months flagged EU-funded |
| `I_type` | Buyer type from name (step 11) |
| `I_legal`, `I_activity` | The buyer's most common TED legal type and main activity in these notices |

**Step 13, test.**
- Base = step 8's full model (`A + Bd + Br`), y12.
- Variants: + placebo (5 random buyer-constant columns), + buyer type, + building, + maintenance, + IT, + all `I_`.
- Splits: train 2019-01 … 2024-01 / test 2025-01 … 2025-10, and train 2019-01 … 2021-01 / test 2022-01 … 2022-10. Seeds 0–2.
- Segments: quiet pairs, and quiet buyers (silent in all medtech).
- Metrics: AUC, average precision, precision in the top 500 per cutoff, and gains over base.
- **UK buyers are excluded**: they left TED after Brexit, so their pairs are trivially negative.

### 4.4 Pages (steps 14, 15, 24)

Each writes one self-contained HTML file (data, CSS and JS inline, no library, works offline). Rerun 14 and 15 after step 9, and 24 after step 23.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 14 | `pages.feed_page` | `feed_2027_probable.csv`, `feed_2027_early_warnings.csv`, `model_summary.json` | `feed_2027.html`: headline numbers, charts, a filterable and sortable table, definitions |
| 15 | `pages.quiet_pairs_page` | `feed_2027_all_pairs.csv`, panel and institution panel at 2026-12-01, `profile_buyer_state.csv` | `results/buyer_level/quiet_pairs_2027.csv`, `quiet_pairs_2027.html` |
| 24 | `pages.step3_page` | `results/step3/step3_tenders_2027.csv`, `step3_likely_suppliers_2027.csv`, `step3_summary.json` | `step3_2027.html`: the step with its 2027 counts, filter backtest, top-5 test against baselines, a filterable table of probable calls and early warnings (7,639 rows) with each pair's top 5 likely suppliers |

Step 15 keeps quiet pairs outside GB and adds the buyer state (silent in all medtech, or active in other groups), buyer type, months since the pair's last call and last notice, call history, and an `institution_signals` text.

### 4.5 Whiteboard step 3 in full (step 23)

`incumbents.build_step3` reads steps 6, 7, 9, 11, 16, 21 and the challenge notices, and writes `results/step3/`. About 10 minutes.

**(a) Filters.** Each is backtested on the 2025 test quarters: probable rows of `results/quiet_pairs/test_predictions.parquet` (score ≥ 0.5), central purchasing bodies themselves left out. A filter may drop pairs only if flagged pairs call clearly less often than the rest; none does, so only the probability cut drops.

| Filter | Rule | Outcome |
|---|---|---|
| Probability | `p_call_12m < 0.5` | stage **below threshold** |
| Direct award | In the 24 months before the cutoff, the pair's last VEAT is later than its last call (or it had no call) | `flag_direct_award_route` |
| Already published | Challenge `competition` notice from a non-TED source for the pair in the 3 months before the cutoff | `flag_national_call_last_3m` (date) |
| Central framework | A central purchasing body (name patterns in the script; national scope = country, regional = its NUTS2) published a call or award in the group in the 48 months before the cutoff, and the buyer is not one itself | `flag_central_framework` (top two body names) |

**(b) Buyer-supplier graph.** One row per (buyer, `cpv4`, date, supplier) win:
- TED: step 9's award table, from 2023-11-01 on.
- OpenTender: records with suppliers. Rows sourced from TED are kept only before 2023-11-01; national rows are kept for all years. Buyers are linked to TED buyers with step 21's `best_match`; unmatched buyers keep their own key. Suppliers are normalised with step 9's `norm_company`.
- An **award** is (buyer, `cpv4`, date) with its set of winners. Awards from 2019-01-01 are used.

**(c) Link model.**
- **Snapshot:** each award is scored with the edges before the start of its quarter.
- **Candidates:** the pair's earlier winners, the buyer's top 25 suppliers by wins (any group), and the top 25 suppliers by 5-year wins in country × group.
- **Features:** `f_pair_wins, f_pair_share, f_pair_events, f_pair_suppliers, f_pair_months_since_win, f_pair_rank, f_buyer_wins, f_buyer_share, f_buyer_groups_won, f_buyer_events, f_buyer_deg, f_sup_deg, f_sup_deg_g, f_pref_attach, f_mkt_share_cg, f_mkt_rank_cg, f_sup_wins_cg_1y, f_sup_months_since_win, f_aa, f_aa_g, f_aa_rank, f_n_candidates`.
- **Adamic-Adar:** AA(b, s) = Σ over buyers z ≠ b that won with s, of Σ over suppliers s′ shared by b and z, of 1 / log(1 + buyers of s′). It is computed on the country graph (all groups) and on the country × group graph.
- **Label:** the candidate is among the award's winners.
- **Model:** `XGBClassifier(n_estimators=300, learning_rate=0.06, tree_method="hist", grow_policy="lossguide", max_leaves=31, max_depth=0, min_child_weight=5, reg_lambda=1.0, subsample=0.8, colsample_bytree=0.8)`, seeds 0–2 averaged for tests.
- **Splits:**
  - main: train on 90,000 awards sampled (seed 0) from 2019-01 … 2025-08; test on all TED awards from 2025-09-01.
  - early: train on the sampled awards before 2023; test on those in 2023–24.
- **Metrics:** candidate recall, top-1, top-5 and reciprocal rank of the best-ranked winner, row AUC and AP. Baselines: history (pair wins, then buyer wins, then market share) and market share.
- **Incumbent check:** the main earlier supplier is the one with the most pair wins, then the latest win. Measured by AUC of its p(win) against "it is among the winners", compared with its pair share.
- **Final model:** refit on all sampled awards.

**(d) Labels for 2027** (cutoff 2026-12-01, step 9 pairs with `p_call_12m ≥ 0.3`):
- `p_call_12m < 0.5` → **below threshold**
- else p(win) of the main earlier supplier ≥ 0.5 → **incumbent renewal**
- else → **outstanding**, written to `step3_outstanding_to_step4.csv`

Other fields:
- `early_warning` = quiet pair and not an incumbent renewal.
- `opportunity_score` = `p_call_12m × (1 − p_incumbent_keeps_step3)`. Pairs without an incumbent use the mean.

---

## 5. Data files

| File | Grain | Rows | Notes |
|---|---|---|---|
| `data/B_long.parquet` | geo × year × feature | 109,474 | geo = NUTS2 or ISO2 |
| `data/ted_notices_slim.parquet` | TED notice (CPV 33*) | 804,573 | step 3 |
| `data/panel_region_year.parquet` | NUTS2 × year | 3,470 | ~100 `B_` columns |
| `data/ted_buyer_notices.parquet` | medtech TED notice | 490,316 | buyer, groups, kind, ends, winners, single bid, value |
| `data/panel_buyer_cpv_quarter.parquet` | pair × cutoff | 1,044,452 | 48,521 pairs, 16,601 buyers, 37 cutoffs |
| `data/panel_institution.parquet` | pair × cutoff | 1,044,452 | `I_` columns |
| `data_raw/ted_buyer/`, `data_raw/ted_inst/` | raw JSONL by month | — | 1.2 GB; resumable pulls |

`data_raw/ted/` (step 1) and `data_raw/eurostat/` (step 2 cache) are not in this checkout. Steps 3–5 can run from the saved parquet files; a full rerun from step 1 pulls them again.

---

## 6. Output schemas

### Feeds (`results/buyer_level/feed_2027_*.csv`)

All four files share these columns, sorted by `opportunity_score` (descending):

| Column | Meaning |
|---|---|
| `buyer_name`, `country`, `nuts2` | Buyer (most common spelling), ISO2, main region |
| `cpv_group` | `cpv4` plus a label, e.g. `3311 imaging (X-ray, MRI, CT, ultrasound)` |
| `p_call_6m`, `p_call_12m` | Probability of a call within 6 / 12 months of 2026-12-01 |
| `expected_window` | `YYYY-MM to YYYY-MM`, or "within 12 months" |
| `evidence` | Plain-text reasons (§4.2) |
| `stage` | below threshold / incumbent renewal / outstanding |
| `incumbent`, `incumbent_last_win` | Main earlier supplier (display name) and its last win date |
| `p_incumbent_keeps` | Incumbent model probability |
| `single_bid_rate` | Pair single-bid rate from the incumbent features |
| `opportunity_score` | `p_call_12m × (1 − p_incumbent_keeps)` |
| `quiet_pair` | No call in the last 12 months |
| `buyer_in_challenge_data` | Buyer also appears in the challenge sample |

| File | Filter | Rows |
|---|---|---|
| `feed_2027_all_pairs.csv` | none | 35,811 |
| `feed_2027_probable.csv` | stage ≠ below threshold | 6,224 (5,838 outstanding, 386 incumbent renewal) |
| `feed_2027_early_warnings.csv` | quiet, `p_call_12m ≥ 0.3`, not incumbent renewal | 1,972 |
| `feed_2027_challenge_buyers.csv` | probable and `buyer_in_challenge_data` | 2,001 |

### Step 3 (`results/step3/`)

| File | Rows | Content |
|---|---|---|
| `step3_tenders_2027.csv` | 9,976 | Step 9's feed columns plus `stage, early_warning, incumbent_step3, incumbent_pair_wins, incumbent_months_since_win, p_incumbent_keeps_step3, likely_suppliers_top5, n_candidate_suppliers, p_new_supplier_wins, flag_central_framework, flag_direct_award_route, flag_national_call_last_3m` |
| `step3_outstanding_to_step4.csv` | 5,833 | stage = outstanding |
| `step3_likely_suppliers_2027.csv` | top 10 per pair | `buyer_name, country, cpv_group, stage, p_call_12m, rank, supplier_name, p_win, wins_in_pair, wins_at_buyer, market_share_country_group, adamic_adar` |
| `step3_summary.json` | | `filter_backtest_2025, graph, link_model_main_split, link_model_early_split, feed_2027, thresholds` |

### Quiet pairs (`results/buyer_level/quiet_pairs_2027.csv`, 24,595 rows)

Columns: `buyer_name, country, nuts2, cpv_group, buyer_type, buyer_state, p_call_12m, p_call_6m, months_since_pair_call, pair_calls_history, months_since_pair_notice, buyer_calls_other_groups_12m, institution_signals, expected_window, evidence, stage, incumbent, p_incumbent_keeps, single_bid_rate, buyer_in_challenge_data`. Sorted by `p_call_12m`.

### Model summaries

- `results/model_summary.json` (first version): `rows, regions, train_years, test_years, n_A, n_B, models, B_on_A_residual_r2, surge_auc`.
- `results/buyer_level/model_summary.json`: `main` and `early` → `y12` and `y6` → each feature set's metrics, `coverage_of_calls_by_known_pairs`, `rows_train`, `rows_test`; plus `incumbent_model`, `challenge_check`, `feed_stages`, `feed_probable_challenge_buyers`, `feed_early_warnings`.

---

## 7. Results (acceptance record)

These are the numbers the current outputs hold. A rerun with the same data should reproduce them to about ±0.002 (fixed seeds; the TED API can return slightly different sets over time).

### Region × year (steps 4–5)

| Measure | late (test 2024–25) | early (test 2022–23) |
|---|---|---|
| R², A only → A + B | 0.771 → 0.776 | 0.896 → 0.935 |
| Surge AUC, A → A + B | 0.58 → 0.63 | no gain |
| Spearman vs challenge 2026 calls | 0.44–0.47 (ceiling ~0.48) | — |

B families that beat the placebo in both splits: imaging and radiotherapy base, economy and fiscal room, EU cohesion health money.

### Buyer level, y12 (step 8)

| | main 2025 | early 2022 |
|---|---|---|
| Base rate (all / quiet) | 0.213 / 0.090 | 0.214 / 0.102 |
| Frequency baseline AUC / AP | 0.824 / 0.624 | 0.817 / 0.629 |
| A AUC / AP | 0.889 / 0.734 | 0.866 / 0.697 |
| A + Bd + Br AUC / AP | 0.889 / 0.732 | 0.869 / 0.697 |
| Precision in top 1,000 (A + Bd + Br) | 0.967 | 0.952 |
| Quiet AUC / AP, frequency baseline | 0.658 / 0.156 | 0.676 / 0.196 |
| Quiet AUC / AP, A | 0.819 / 0.345 | 0.794 / 0.321 |
| Quiet AUC / AP, A + Bd + Br | 0.825 / 0.350 | 0.803 / 0.325 |
| Coverage of calls by known pairs | 0.674 | 0.689 |

### Incumbents and challenge check (step 9)

| Measure | Value |
|---|---|
| Incumbent keep rate (test) | 0.261 |
| Incumbent model AUC / AP (share-only baseline AUC) | 0.771 / 0.597 (0.689) |
| Challenge: AUC on challenge buyers (frequency baseline) | 0.638 (0.640) |
| Challenge: AUC on national-only calls | 0.584 |
| Challenge: ceiling with TED truth / model vs TED truth | 0.771 / 0.812 |
| Challenge calls from known pairs (all / TED / national) | 0.687 / 0.775 / 0.634 |

### Whiteboard step 3 (step 23)

| Measure | Main (TED, Sep 2025 – Nov 2026) | Early (2023–24) |
|---|---|---|
| Awards / winner among candidates | 42,027 / 0.769 | 29,091 / 0.722 |
| Top 1 / top 5 (winner among candidates) | 0.312 / 0.595 | 0.255 / 0.546 |
| Top 5, history / market-share baseline | 0.571 / 0.474 | 0.508 / 0.418 |
| Row AUC (history baseline) | 0.875 (0.783) | 0.855 (0.703) |
| Incumbent keep rate | 0.251 | 0.184 |
| Incumbent AUC (pair-share baseline) | 0.760 (0.675) | 0.730 (0.674) |
| Filter backtest, call rate flagged / rest: direct, central framework | 0.718 / 0.753, 0.750 / 0.753 | |
| 2027 stages: outstanding / incumbent renewal / below threshold | 5,833 / 417 / 3,726 | |

### Institution signals (step 13, silent buyers)

| Test | AUC | AP | Precision top 500 |
|---|---|---|---|
| 2025 | 0.734 → 0.756 | 0.132 → 0.141 | 0.196 → 0.215 |
| 2022 | 0.704 → 0.735 | 0.134 → 0.148 | 0.201 → 0.227 |

Placebo moves AP by about −0.004, so gains below that are noise. Buyer type is the most useful single family.

---

## 8. Rules and constraints

- **No look-ahead.** Features use notices strictly before the cutoff. Regional B is taken as of t − 2. Every training window's target period closes before the first test cutoff.
- **The challenge sample is for checking only.** It is never used as training data.
- **No personal data.** Contact persons, e-mails and phones are never pulled or written. Supplier and buyer names are organisations.
- **Placebo control.** Every "B helps" claim is measured against random columns of the same shape (region-, pair- or buyer-constant).
- **Two splits.** Every model result is reported on an eForms-era test and a pre-eForms test.
- **Seeds.** Headline models average seeds 0, 1, 2 (regressors in steps 4–5 use 0–4). The placebo generator uses seed 0 (step 8) or 1 (step 13).

---

## 9. Environment and rerun

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install pyarrow duckdb scikit-learn scipy matplotlib requests pandas pypdf rapidfuzz pillow xgboost
```

On macOS, XGBoost (step 23) also needs the OpenMP runtime:

```bash
brew install libomp
```

Then, from `first_iteration/`: the pulls one by one (`python run.py pull_ted_buyers`, …; hours, rate-limited), then `python run.py all` (data, models, pages; `region` separately, it needs the step-1 pull), or `python run.py heavy` for everything after the pulls under both evaluation schemes. `region_relevance` runs both of its splits itself. The challenge sample must be at `data/win-before-the-tender-drops/` in the repo root (git-lfs, or `hf download viran-ai/win-before-the-tender-drops --repo-type dataset`).

| Step | Approximate time |
|---|---|
| 1 | 25 min |
| 6 | 1 h |
| 7 | 4 min |
| 8 | 30 min |
| 9 | 10 min |
| others | a few minutes each |

---

## 10. Known limits

- **Buyer identity by name.** Name variants of one buyer stay split (guess: a modest effect). 712 of 833 challenge buyers with medtech calls match a TED buyer.
- **Coverage.** About a third of calls come from pairs with no TED history in 6 years; a pair model cannot see them.
- **eForms break.** Contract ends, winners, bids and EU funds exist only from about Nov 2023. TED medtech calls jump from 16.5k (2023) to 31k (2025), likely from the eForms switch **(guess)**.
- **Windows are rules.** About 1% of probable pairs get a window beyond 12 months.
- **Supplier names** are only lightly normalised, which makes "incumbent keeps" a little low.
- **Thresholds are placeholders:** call 0.5, incumbent 0.5, early warning 0.3. The first two are the whiteboard's open questions.
- **Step 3's link model** leans on the pair's own history; network features add only about 2–4 points of top-5 hit rate. About a quarter of winners are outside every candidate list. Central purchasing bodies are found by a hand-made list of name patterns.
- **Buyer type from names** leaves 37% of quiet rows as "other".
- **UK** is excluded from the quiet-pair study and page, but still in the step 8 model and the main feed.
- **Tree models** cannot forecast above levels seen in training (matters for the region outlook).
- **Not pulled:** RRF scoreboard (Qlik websocket only), OpenTender (refuses automated access), COCIR equipment age (PDF only), EUDAMED.

---

## 11. Open questions for iteration 2

1. Replace the 0.5 / 0.5 / 0.3 thresholds with values chosen from costs or from the users' capacity.
2. Merge buyers by eForms `buyer-identifier` (2024+), then match buyers to outside registers by official id (FINESS, SIRET, REGON, NIP, codice fiscale).
3. Add procurement plans (Poland e-Zamówienia, Italy programma triennale, Spain PLACSP consultations), equipment registers (Italy GRAP, Spain CNH, France SAE) and funding lists (Kohesio, EIB, German KHZF). See [QUIET_PAIRS.md](QUIET_PAIRS.md).
4. Link national portals to close the coverage gap, and read PIN and document text.
5. Drop UK pairs from the main model and feed.
6. Build whiteboard steps 4–6: supplier matching, TenderKG, call brief.
