# Review of iteration 1, and what changed

*28–29 Nov 2026. The first iteration was reviewed against the goal it serves: deals a supplier can act on early. Problems found are listed with what was done about each. Numbers from the full rerun (`python run.py heavy`) are in [Results of the rerun](#results-of-the-rerun).*

## The goal

The feed should surface three kinds of deal:

1. **Open renewal.** A call is likely, and the current supplier is unlikely to keep the business.
2. **New category at a known buyer.** The buyer has bought medtech (CPV 33) before, but never in the CPV group where a call is now likely, so nobody holds that business there.
3. **New buyer.** An organisation that has just started buying medtech.

## Is the pipeline working?

It runs end to end and its outputs are consistent (no duplicate pairs, every feed row joins the panel). But the review found one data problem that runs through everything, plus several problems in the incumbent probability.

### 1. eForms corrigenda were counted as new calls (fixed)

eForms (TED from about Nov 2023) has no separate corrigendum type. A corrected notice is republished as a new version under its original type, so a corrected contract notice (`cn-standard`) looked like a second call. Legacy TED had a `corr` type, which the pipeline counted as a "change".

| Year | "Change" notices | Calls as counted | Calls, versions removed |
|---|---|---|---|
| 2021 | 8,163 | 15,856 | 15,856 |
| 2022 | 9,014 | 17,414 | 17,414 |
| 2023 | 9,503 | 19,792 | 19,229 |
| 2024 | 1,365 | 26,778 | 18,235 |
| 2025 | 1,234 | 31,737 | 20,366 |
| 2026 | 1,934 | 30,950 | 18,980 |

- **32–39% of 2024–26 "calls" repeat a call** by the same buyer with the same title, at a median of 17 days.
- Without them, calls per year are flat. The jump from 16.5k to 31k that the README put down to "the eForms switch" was these versions, not more tenders.
- Award notices have the same problem: 29–32% repeat within 90 days.

How it affected the project:

| Where | Effect |
|---|---|
| Target (call within 12 months) | Small: 1.2–2.2% of positive pairs per quarter were positive only through a version of a call published before the cutoff |
| Count features (`A_calls_1y`, `A_calls_3y`, `A_buyer_calls_12m` – the strongest feature) | Inflated about 60% in the eForms years (mean `A_calls_1y` 4.2 against 2.6); changed for 47% of pairs. Training (mostly 2019–23) and the 2027 feed (all eForms) read the same feature on different scales |
| Gap features (`A_median_gap`, dueness) | Partly protected: gaps under a month were already dropped |
| Change features (`Bd_changes_12m`) | Broken after 2023: corrigenda vanished from "change" into "call" |
| Incumbent graph | Repeated award versions doubled pair wins and created "incumbent keeps" labels from one award |
| Region model (iteration 1) | Same inflation in its 2024–26 counts. Not rerun: it needs the raw step-1 pull, which is not in the repo |

**Fix** (`panel.mark_eforms_versions`, applied when the notice table is built):

- A call with the same buyer and normalised title as a call in the previous 90 days becomes kind `change`, flagged `is_version`.
- An award is treated the same way, but only if its winners are among the earlier notice's winners. Separate lot awards with other winners stay awards.
- Pre-eForms notices carry no title in our pull and were never affected.

**Still a heuristic.** The exact fix is TED's procedure identifier and notice version, which the pull did not keep. A genuine re-tender with an unchanged title within 90 days is also merged.

### 2. How the incumbent probability works, and what was wrong with it

**How it works** (whiteboard step 3, the OECD OPSI approach):

1. For each award, candidate suppliers are collected: the pair's earlier winners, the buyer's top 25 suppliers, and the top 25 suppliers in the CPV group and country.
2. An XGBoost link model scores each candidate's chance of being among the winners. Features: pair history, buyer history, market share, Adamic-Adar, preferential attachment.
3. The incumbent is the pair's main earlier supplier. Its score is `p_incumbent_keeps`.
4. If it is at least 0.5, the pair is an "incumbent renewal"; otherwise "outstanding".
5. `opportunity_score = p_call_12m × (1 − p_incumbent_keeps)`.

What the review found:

| Problem | Effect | Done |
|---|---|---|
| **Horizon mismatch.** Training scored each award with the graph at the start of its quarter (0–3 months before). The feed scores awards 3–18 months after the cutoff | Recent winners looked more likely to win again than they are a year out | Snapshots now lag `HORIZON_Q = 3` quarters (9–12 months) |
| **Stale national data.** OpenTender's national rows end in 2022–24, so at the feed cutoff they are about 2 years old. Training saw them fresh | Incumbents in Italy, Portugal and Spain looked dormant in the feed | Training hides national rows from the 24 months before each snapshot, as old as they are in the feed |
| **"Probability a new supplier wins" was `1 − max p(win)`.** Per-supplier scores do not add up (lots, multi-supplier frameworks) | Not a probability of anything | New **newcomer model**: one row per award, label "a supplier with no earlier win in the pair wins" |
| **Calibration** | Checked: the raw p(win) of incumbents was already well calibrated (calibration error 0.02). Isotonic recalibration fitted on an earlier period made it worse | The calibration step is kept but used only when it lowers the Brier score out of sample; so far it never has |
| **Supplier names split one company into several** ("13 zarys international group", "pakiet 10 …", "konsorcjum firm …", and "ł" lost so "spółka" became "spo ka") | Lower pair shares, so lower keep rates and top-k hits | `incumbents.norm_supplier`: transliteration, long legal forms, lot and consortium prefixes. 56,980 → 53,083 supplier keys |
| **Train/test overlap.** Training used awards up to the test start, whose outcomes were not yet known at the test snapshots | Slight optimism | Training now ends one horizon before the test |
| **"Incumbent" is a weak idea in fragmented pairs.** A supplier new to the pair wins at least one lot in about two thirds of awards (three quarters for pairs with history) | The 0.5 renewal threshold is rarely reached; most pairs are "outstanding" | Newcomer probability shown next to the incumbent's; deal type 1 also requires p(keep) < 0.25 |
| **Group 3300 (`33000000`) holds pharma and wholesalers.** Its top winners are Slovenian wholesalers (Sanolabor, Kemofarmacija) and pharma (Pfizer at the Belgian buying centre) | Noise in the medtech feed | **Not fixed.** Needs 8-digit CPVs, which the notice table does not keep |

Effect of the horizon and national-lag changes (link model, 15,000 training and 6,000 test awards each, `results/review/step3_horizon_lag_ablation.csv`):

| Horizon (quarters) | National lag (months) | Top-5 hit | Incumbent AUC | Keep rate | Mean p(keep) | 2027 renewals |
|---|---|---|---|---|---|---|
| 0 (first version) | 0 | 0.606 | 0.749 | 0.257 | 0.258 | 509 |
| 0 | 24 | 0.602 | 0.747 | 0.258 | 0.263 | 479 |
| 3 | 0 | 0.595 | 0.732 | 0.237 | 0.222 | 349 |
| 3 (new default) | 24 | 0.590 | 0.723 | 0.235 | 0.211 | 326 |

Predicting a year ahead costs 0.02–0.03 incumbent AUC. That is the honest price of the question the feed asks. Fewer pairs now count as safe renewals.

### 3. The panel could not see deal types 2 and 3 (fixed)

A panel row exists only for a buyer × group pair with a TED notice in the last 6 years. So a first call in a new group, or by a new buyer, is never scored. These are exactly deal types 2 and 3, and they are the third of calls the README calls "coverage":

| Cutoff | Pairs that called within 12 months | Known pair (type 1 space) | Known buyer, new group (type 2) | New buyer (type 3) |
|---|---|---|---|---|
| 2024-01 | 9,569 | 62% | 15% | 23% |
| 2025-01 | 10,373 | 67% | 17% | 16% |
| 2025-10 | 11,114 | 69% | 16% | 16% |

(Counted on the notices before the version fix.)

The new `deals` stage (`pipeline/deals.py`) adds:

- **Type 2 model.** One row per active buyer × group it has no notice in. Label: a call in that group within 12 months. Features:
  - buyer activity
  - the group's popularity in the country
  - a **basket score**: what buyers with the same groups also buy, P(g | g′)
  - the buyer's current calls next to the group
  - its national-only history in the group (24-month lag)
  - building, maintenance and medical-IT notices
  - month of year
- **Type 3 checks and leads.**
  - New buyers (first medtech notice in the last 12 months).
  - A check for renamed or re-spelled buyers: about 13% of "new" buyers in 2021–25 look like an older buyer's name.
  - **Pre-medtech leads:** health buyers with building, maintenance or medical-IT notices on TED but no medtech notice yet, each scored with the backtested rate of a first medtech call.
- **One list:** `results/deals/deals_2027.csv`, all three types with p(call), deal score, a plain reason, market leaders, and the buyer's own suppliers that also sell in the group.

### 4. Smaller findings

- **No month-of-year features.** Cutoffs are quarter starts, so only `A_quarter` existed, and the December feed cutoff is a month no training cutoff has. Added:
  - `A_month`
  - `A_season_share_next3m` and `A_season_share_next6m`: share of the pair's past calls in the next 3 or 6 calendar months
  - `A_season_months_to_usual`: months until the pair's usual calling month
  - `A_buyer_season_share_next3m`
  - for the type-2 model: the cutoff month and the buyer's seasonality

  The relative versions work for any cutoff month. `A_month` = 12 in the feed is still outside training (the trees treat it like October).
- **Filters on the board** (direct awards, central frameworks) do not lower call rates (backtest unchanged), so they stay flags.
- **EUDAMED** joins to winners only by name. Manufacturers' legal names (e.g. "Siemens Healthineers AG") rarely match local selling subsidiaries, so the match rate is low (see step 4 results).

## Whiteboard step 4: match outstanding tenders to suppliers

`pipeline/match.py` (`python run.py match_suppliers`) builds the board's cascade:

1. **Cheap filter.** The top 60 suppliers in the group and country, the buyer's own suppliers, and the pair's earlier winners.
2. **Fit and eligibility, as features.** This stands in for the board's LLM agents, which need call text, and a predicted call has none yet. Features:
   - products: wins in the group, in other groups, Europe-wide
   - countries served
   - size and activity
   - EUDAMED registration (manufacturer, importer, authorised representative, in the country)
   - **title fit:** TF-IDF cosine between the pair's earlier call titles and the supplier's won-contract titles
3. **Relevance.** XGBoost on step 3's link features plus the fit features, then a logistic blend with title fit fitted on the validation block. Titles exist only from Nov 2023, too late for the training block to learn them.

Evaluation follows the board: precision at k on a time-based split, from the supplier's side. For each supplier, its candidate test awards are ranked and the top 10 checked. The "newcomer" view counts only awards where the supplier had no earlier win in the pair, which is the case step 4 is for.

Outputs:

- `results/step4/step4_matches_2027.csv`: top 10 suppliers per 2027 deal, with relevance, incumbent and existing-supplier flags, and a reason.
- `results/step4/step4_supplier_feed_2027.csv`: each supplier's top 25 deals where it is not the incumbent, ranked by p(call) × relevance.

## Evaluation: two schemes, lag handled

`SPLIT_SCHEME` (`pipeline/common.py`; `python run.py --scheme 70_15_15 models`):

- **asis.** The splits each stage was built with.
  - Call models: train cutoffs 2019-01 to 2024-01, test 2025, plus a 2022 check.
  - Link and step-4 models: test on TED awards from 2025-09-01, training one horizon earlier.
- **70_15_15.** Rows in time order, split 70 / 15 / 15 among the rows kept.
  - A **purge gap** as long as the label window sits between blocks (12 or 6 months for calls; horizon + 1 quarter for awards). No training label is decided after validation starts, and no validation label after the test starts.
  - The block edges are chosen so the kept rows split 70/15/15.
  - Validation picks the boosting rounds (call model, type-2 model), decides the incumbent calibration, and fits the step-4 blend. The test block is scored once.
  - For the 12-month call label: train 2019-01 to 2022-10, validation 2023-10 to 2024-04, test 2025-07 to 2025-10 (70 / 18 / 13% of kept rows; quarterly cutoffs set the granularity).

Lag in every scheme:

- Features use only notices published before the cutoff.
- National data enters with a 24-month lag.
- The link and match models see the graph 9–12 months before each award.

## Code layout

The 25 numbered scripts in `code/` are now one package, `pipeline/`, with one entry point. `tools/build_package.py` records how the package was built from `code/`; `code/` was removed after the rerun.

| Module | Stages (`python run.py <stage>`) | Was |
|---|---|---|
| `pull_ted.py` | `pull_ted_history`, `pull_ted_buyers`, `pull_ted_institutions` | 01, 06, 10 |
| `pull_sources.py` | `pull_b_sources`, `pull_opentender`, `pull_eudamed`, `pull_rrf`, `extract_cocir` | 02 (+ eurostat.py), 16, 17, 18, 19 |
| `region.py` | `build_region_panel`, `region_relevance`, `region_outlook` | 03, 04, 05 |
| `panel.py` | `build_panel`, `build_institution_features`, `build_national_tenders`, `build_new_signal_features` | 07, 12, 20, 21 |
| `call_model.py` | `evaluate_call_model`, `profile_quiet_pairs`, `test_institution_signals`, `test_new_signals` | 08, 11, 13, 22 |
| `feed.py` | `build_feed` | 09 |
| `incumbents.py` | `build_step3` | 23 |
| `deals.py` | `build_deals` | 25 (new) |
| `match.py` | `match_suppliers` | new (whiteboard step 4) |
| `dashboard.py` | `dashboard_data` (replaces the HTML pages `feed_page`, `quiet_pairs_page`, `step3_page`, `foresight_page`; the quiet-pairs CSV moved to `feed.build_quiet_pairs`) | 14, 15, 24 |
| `common.py` | paths, `SPLIT_SCHEME`, the purged 70/15/15 split | new |

Groups: `python run.py data | models | pages | all | heavy`, and `pulls` and `region` on their own. `python run.py --list` shows everything.

## Results of the rerun

`python run.py heavy`, 28–29 Nov 2026, on the notice table with eForms versions removed and the month-of-year features added. Each stage's log is in `results/logs/<scheme>/` (not tracked by git). Side by side: `results/review/scheme_comparison.csv` (`python tools/compare_schemes.py`).

**Test splits:**

- asis: call model trained on cutoffs 2019-01 to 2024-01, tested on 2025; link and step-4 models tested on TED awards from 2025-09.
- 70/15/15, cutoffs (12-month label): train 2019-01 to 2022-10, validation 2023-10 to 2024-04, test 2025-07 to 2025-10.
- 70/15/15, awards: train 2019-01 to 2023-06, validation 2024-06 to 2025-01, test 2026-02 to 2026-11. Kept rows split 70 / 15.5 / 14.8%; 22% of awards fall in the purge gaps.

| Model | Measure | asis | 70/15/15 |
|---|---|---|---|
| Call model, 12 months, signal A | AUC / average precision | 0.883 / 0.724 | 0.881 / 0.723 |
| | Frequency baseline, AUC / AP | 0.814 / 0.602 | 0.818 / 0.617 |
| | Quiet pairs, AUC / AP (base rate 9–10%) | 0.813 / 0.351 | 0.812 / 0.354 |
| | A + all B, quiet pairs AP | 0.357 | 0.355 |
| Call model, 6 months, signal A | AUC / AP | 0.888 / 0.654 | 0.885 / 0.649 |
| | Validation: boosting rounds chosen | n/a | 250 (AP 0.626–0.628 for 100–500) |
| Link model (step 3) | Winner in top 5 of candidates / candidate recall | 0.569 / 0.727 | 0.567 / 0.729 |
| Incumbent keeps | Keep rate / AUC / pair-share baseline | 0.201 / 0.705 / 0.616 | 0.202 / 0.700 / 0.620 |
| | Calibration error (raw) / recalibration used | 0.013 / no | 0.014 / no |
| Newcomer wins | Rate / AUC / AUC for pairs with history | 0.778 / 0.804 / 0.738 | 0.770 / 0.803 / 0.736 |
| New category (type 2) | AUC / AP / base rate | 0.852 / 0.142 / 0.019 | 0.852 / 0.144 / 0.018 |
| | Precision, top 500 per quarter (country-popularity baseline) | 0.297 (0.026) | 0.291 (0.023) |
| | New buyers only: AUC / AP | 0.794 / 0.161 | 0.802 / 0.160 |
| Step 4 match | Supplier precision@10 / recall@10 | 0.161 / 0.376 | 0.163 / 0.363 |
| | Market-share baseline, precision@10 / recall@10 | 0.102 / 0.267 | 0.106 / 0.270 |
| | Newcomer matches: precision@10 (baseline) | 0.091 (0.069) | 0.089 (0.070) |
| | Newcomer winner among the top 10 newcomers (baseline) | 0.569 (0.543) | 0.568 (0.532) |

**What it says:**

- **The two schemes agree to within 0.01 everywhere.** The results do not depend on where the split falls. The 70/15/15 training block ends in Oct 2022, so it never sees eForms features (contract ends, titles), and still scores the same on 2025. Those features add little to the call model.
- **The eForms fix did not cost accuracy.** The call model scores as before (AUC 0.89 → 0.88; quiet-pair AP 0.34 → 0.35). Its counts now mean the same before and after 2023.
- **The incumbent's grip is weaker than iteration 1 said.**
  - Without duplicated award versions and with a one-year horizon, the main earlier supplier wins again in 20% of awards (first version: 25–26%).
  - The model predicts it at AUC 0.70 (first version: 0.76, partly from the duplicates).
  - Its probabilities are well calibrated as they are.
  - In 78% of awards at least one winner is new to the pair, and the newcomer model ranks those at AUC 0.80.
- **Deal type 2 is learnable.** The new-category model is right for 30% of its top 500 per quarter, against a 1.9% base rate and 2.5% for the obvious baseline. The basket score (what similar buyers buy) is its most useful added family (−0.005 AP without it).
- **Deal type 3 is partly learnable.**
  - New buyers call again as often as established ones (26% against 25% within 12 months), and the pair model ranks them less well (AUC 0.78 against 0.89).
  - Pre-medtech leads (health building, maintenance or medical-IT notices, no medtech notice yet) make a first medtech call within 12 months only 4.6% of the time. Medical IT and maintenance (5.6–5.9%) beat buildings (3.8%). Treat them as a watch list, not deals.
- **Step 4 beats the market-share baseline.**
  - Precision@10 is 0.16 against 0.10. For the newcomer case step 4 is for, it is 0.09 against 0.07.
  - The fit features add nothing measurable: EUDAMED names match only 22% of candidate suppliers, and titles exist only from Nov 2023.
  - The title blend's weight differs by validation window (0.85 under asis, 0.02 under 70/15/15), so title fit is not a stable signal yet.

**2027 outputs (asis, cutoff 2026-12-01):**

| File | Rows |
|---|---|
| `results/step3/step3_tenders_2027.csv` | 9,116 pairs with p ≥ 0.3: 5,339 outstanding, 167 incumbent renewals, 3,610 below threshold (1,820 early warnings) |
| `results/deals/deals_2027.csv` | 3,901 open renewals (type 1), 165 new categories at known buyers (type 2), 474 new-buyer deals and 496 pre-medtech leads (type 3) |
| `results/step4/step4_matches_2027.csv` | 44,841 rows: top 10 suppliers for 4,540 deals |
| `results/step4/step4_supplier_feed_2027.csv` | 9,863 suppliers, each with its top 25 deals where it is not the incumbent |

The 70/15/15 run writes the same files under `results/split_70_15_15/`. Its models are fitted only on its training block, so its 2027 lists are slightly shorter (e.g. 91 type-2 deals). Use the asis files as the feed.

## Shortcomings that remain

1. **Version detection is a title heuristic.** Re-pull with TED's procedure identifier and notice version to group notices exactly.
2. **Group 3300 mixes pharma and wholesale.** Keep 8-digit CPVs and drop pharma codes (the board's rule "CPV 33 excluding 3360 and 3369").
3. **The region model (iteration 1) still has the eForms inflation.** It needs the raw CPV-33 pull to rebuild.
4. **Buyer identity is name-based.** Renames and spelling variants split buyers. About 13% of "new buyers" look like renames; they are flagged, not merged. eForms `buyer-identifier` and national registers would fix this.
5. **Truly new buyers with no TED notice at all are invisible.** That needs registers of new hospitals and health authorities, or national portals.
6. **Step 4 has no supplier catalogue.** Product fit comes from past wins and titles. A real supplier profile (catalogue, MDR certificates) would replace the stand-in for the LLM agents. EUDAMED certificates are not in the public API.
7. **OpenTender ends in 2022–24**, so national history is 2+ years old in the feed. Live national portals (Italy, Portugal, Spain, Poland) would refresh it.
8. **Thresholds are still placeholders:** call 0.5, renewal 0.5, deal type 1 p(keep) < 0.25, types 2 and 3 p ≥ 0.3. They should come from users' capacity or costs.
9. **OpenTender's CC BY-NC-SA licence** reaches the incumbent, deals and step-4 outputs.
10. **Supplier keys are cross-country.** "b braun medical" joins the Czech, Portuguese and German subsidiaries, and the display name is the most common spelling anywhere. A Czech buyer's list can therefore show "B BRAUN MEDICAL, LDA". Keep the key per country, or show the local spelling.
11. **EUDAMED matches only 22% of candidate suppliers by name.** Matching by VAT number (in both EUDAMED and eForms winner ids) would do better.
12. **Title fit is not stable yet** (blend weight 0.85 or 0.02 depending on the validation window). It needs more eForms years, or the call documents (the challenge data has 55k from 2026).
13. **The TED-only incumbent model and the call feed (`build_feed`) are the same in both schemes.** Only their output folder differs: the feed is production, trained with a lag on all labelled cutoffs. The scheme changes the evaluations and steps 3, 4 and the deals.
14. **`A_month` is 12 only at the feed cutoff** (training cutoffs are quarter starts). The relative seasonality features carry the information. A monthly panel would remove the gap but triple its size.
15. **The 70/15/15 outputs duplicate the asis feeds** (107 MB under `results/split_70_15_15/`). Keep only the summaries there if repository size matters.
16. **Steps 5 and 6 (29 Nov 2026, [STEPS_5_6.md](STEPS_5_6.md)).** The exact version count is now known: TED's procedure identifier (in the new `pull_ted_calls`) groups the eForms medtech call notices into procedures, and 32.5% of the notices are re-versions. That agrees with the title heuristic in point 1. The notice table could switch to the identifier for eForms notices. The call brief only beats the country baseline where the buyer has called in the group before, so deal types 2 and 3 get country templates.
