# First iteration: which B data helps predict medtech tenders?

*Built 28 Nov 2026. A first version: numbers are indicative, guesses are marked **(guess)**.*

> **Reviewed and rerun 29 Nov 2026: see [REVIEW.md](REVIEW.md).** The review found that eForms corrigenda were counted as new calls (about a third of 2024–26 "calls"), fixed the incumbent probability (horizon, stale national data, newcomer model, supplier names), added the two deal types the panel could not see (new category at a known buyer, new buyer), built whiteboard step 4 (matching tenders to suppliers), and added a purged 70/15/15 time split next to the original one. Numbers in the sections below are from before the review unless REVIEW.md repeats them.

> **Whiteboard steps 5 and 6 built 29 Nov 2026: see [STEPS_5_6.md](STEPS_5_6.md); browse the output in the [React dashboard](dashboard/README.md).** Step 5 writes every predicted tender into a TenderKG-style graph with its signals and the notices behind them (99.98% of deals linked to evidence) and builds a feed per company with competitors. Step 6 drafts each call before it is published: procedure, lots, award and selection criteria, value and timeline, every line sourced. Backtested on 12,000 calls, it beats the country baseline on 10 of 12 fields where the buyer has called in the group before (price-only award 81% against 72%, price weight 76% against 59%).

> **Hannes's Predikt signals tested 29 Nov 2026: see [HANNES_SIGNALS.md](HANNES_SIGNALS.md).** His models in `training-data/` aren't connected to this pipeline and can't be used as they are: the classifier's negatives leak the label, and the survival model predicts 0 everywhere. Of the five signals he adds that we lacked, only the regional cascade (same-group calls in the country and region in the last 3–12 months) beats its placebo, on quiet pairs in all three tests (+0.002 to +0.004 average precision). Elections, the fiscal quarter, MDR deadlines and health-spending growth don't.

## Code layout

All code is in `pipeline/`, run through one entry point (the old numbered scripts in `code/` were merged into it):

```bash
python run.py --list
```

```bash
python run.py heavy
```

`heavy` reruns everything after the data pulls, under both evaluation schemes (`asis` and `70_15_15`, see `pipeline/common.py`), logging each stage to `results/logs/<scheme>/`. Groups: `data`, `models`, `pages`, `all`; `pulls` and `region` run on their own. The `pages` group is `dashboard_data`, which writes the JSON for the [React dashboard](dashboard/README.md) (the self-contained HTML pages it replaces were removed on 29 Nov 2026). REVIEW.md has the module-to-old-step table; the step numbers used below are the old script numbers.

## Refinement: from regions to buyers (steps 6–9)

The first version below counted calls per NUTS2 region and year. The whiteboard ("Tender Foresight Pipeline") and Viran's brief ("spot demand before the tender is published") need something a company can act on: **which buyer will publish a call in which CPV group, and when**. The refinement rebuilds the model at that level and adds whiteboard step 3 (filter and incumbents) and an output feed.

**Unit:** buyer × 4-digit medtech CPV group (331x, 3300) × quarter, 2018–2026. **Target:** the buyer publishes a medtech call in that group within 6 or 12 months. **History:** 485,700 medtech TED notices, Nov 2016 to Nov 2026, pulled again with the buyer and the eForms contract fields kept: 46,746 buyer × CPV pairs, 15,784 buyers. **UK buyers are left out** (Brexit): they left TED on 1 Jan 2021, so from then on every UK pair looked silent and taught the model that UK buyers never call. Dropping them changed the scores by less than 0.005.

### The short answer

- **The buying clock (signal A) predicts well.** On 2025 (trained on 2019–2023, 12-month window): AUC 0.89, average precision 0.73 against a 21% base rate. 96% of each quarter's top 1,000 pairs did publish a call. A simple "who bought most in 3 years" baseline reaches AUC 0.82 and average precision 0.62.
- **The useful part is the quiet pairs.** These are pairs with no call in the last 12 months. Frequent buyers are easy to predict, but a company gains most from a call nobody expects. On quiet pairs the base rate is 9%:

  | | AUC | Avg. precision | Precision, top 1,000 |
  |---|---|---|---|
  | Frequency baseline | 0.65 | 0.16 | 0.23 |
  | Signal A | 0.81 | 0.34 | 0.47 |

  The pre-eForms test (2022) gives the same picture: on quiet pairs, A has AUC 0.78 and average precision 0.33.
- **Signal B adds little, and mostly on quiet pairs.** All B together lifts quiet-pair AUC by 0.006 (2025) and 0.004 (2022), where a placebo adds nothing. On all pairs it changes nothing.
  - **PINs and market consultations** beat the placebo in both splits (+0.0009 and +0.0015 average precision), the most of any family in 2025. Over A alone the gain is about zero. `Bd_months_since_pin` is the top B feature.
  - **Modifications and direct awards** beat the placebo slightly (+0.0005 in both splits). **Single bids, EU funds, framework:** about zero.
  - **Iteration 1's regional B** (imaging base, economy, cohesion money): −0.005 overall in 2025, so at buyer level it is only a weak prior for quiet pairs.
- **eForms contract end dates help (+0.002 average precision)**, but they only exist on notices since about Nov 2023, and for 28–38% of pairs.
- **The strongest single feature is the buyer's total medtech calls in the last 12 months.** Activity anywhere at the buyer predicts activity in each group.
- **Coverage is the main limit.** Only 67% of the calls in a 12-month window come from a buyer × CPV pair the panel already knew. The other third are buyers or categories with no TED history in 6 years. A pair-level model can't see those; they need text or plan signals (whiteboard step 2, A4).
- **Incumbents (whiteboard step 3, OECD OPSI approach; step 23 now builds the whole step, see below):**
  - The pair's main earlier supplier wins the next award only 26% of the time.
  - A buyer-supplier network model predicts when it does with AUC 0.77, against 0.69 for the supplier's past share alone.
  - In the feed, 381 of 6,250 probable calls are labelled "incumbent renewal".
- **Single bids are common.** The median probable pair had a single bid in 56% of its past awards, which matches the 40% single-bid rate in the challenge data. This is the "be early, be the only bidder" opportunity from the notes.
- **Check against the challenge sample.** Scored on 2026-04-01 for the next 6 months:
  - Among challenge buyers, the model ranks the sample's calls at AUC 0.64, the same as the frequency baseline. On national-only calls it gets 0.58.
  - The ceiling is low: even scoring with what TED itself shows happened only reaches 0.77, because the sample covers each buyer's calls only partly.
  - On the same pairs, the model reaches 0.81 against TED's truth.
  - 69% of the sample's calls come from pairs the model knows: 78% of TED ones and 63% of national ones.

**What this means for the pipeline (guess):**
- Rank by the buyer clock.
- Present the **early warnings** (quiet pairs with a high probability) as the product, rather than the frequent buyers everyone already watches.
- Spend the next effort on coverage: link national portals and read PIN, plan and document text.

More regional B data won't move the result.

**Follow-up: quiet pairs and institution data.** Steps 10–13 study the quiet pairs, who they are, where the model misses them, and whether data about the institutions helps. See [QUIET_PAIRS.md](QUIET_PAIRS.md).

## Whiteboard step 3 in full: filter, match, label incumbents (step 23)

Step 9 built only part of the board's step 3: the 0.5 probability cut, and a TED-only check on whether the pair's main earlier supplier wins again. Step 23 adds the rest: the board's other three filters, and the OECD OPSI-style buyer-supplier model that ranks which suppliers each buyer is likely to buy from. Its stages replace step 9's in `results/step3/`.

### The short answer

- **Only the probability cut drops anything.** The board's other three filters were tested on the 2025 test quarters (step 11's out-of-sample scores) before being allowed to drop pairs, and none of them earned it:

  | Filter on the board | Built in, or tested | Probable pairs flagged (2025) | Call rate, flagged / rest |
  |---|---|---|---|
  | Probability below 0.5 | Drops the pair, as in step 9 | | |
  | Direct awards (subtype 25) | Built into the target: a VEAT is never counted as a call. Pairs whose last route was a VEAT with no call since are flagged | 298 | 0.72 / 0.75 |
  | Calls already published | Built into the target: only calls after the cutoff count. A national-portal call in the challenge data in the last 3 months is flagged | not testable | |
  | Category under a central framework | A central purchasing body (148 found by name) called or awarded in the group, in the buyer's country or region, in 48 months. Flagged with its name | 2,325 | 0.75 / 0.75 |

  Flagged pairs still publish calls about as often as the rest, so dropping them would lose real calls. The step-3 model already sees the buyer's own behaviour, so these rules add nothing. The flags stay as context: a central-framework flag says the call may come from the central body (CONSIP, Adda, Sansia, RESAH, …) instead of the hospital.
- **The supplier graph now reaches back to 2017.** TED has winner names only from Nov 2023. Adding OpenTender's supplier names (2017–24, national portals and TED) gives 1.2 million wins: 13,863 buyers and 56,710 suppliers.
- **The link model ranks the real winner well, but mostly through the pair's own history.** For each award it ranks about 90 candidate suppliers: the pair's earlier winners, the buyer's top 25, and the top 25 in the group and country.

  | Test | Winner among candidates | Top 1 | Top 5 | Top 5, history baseline | Top 5, market-share baseline |
  |---|---|---|---|---|---|
  | TED awards Sep 2025 – Nov 2026 (42,027) | 77% | 31% | **59.5%** | 57% | 47% |
  | Awards 2023–24, trained before 2023 (29,091) | 72% | 26% | **55%** | 51% | 42% |

  Top 1 and top 5 count awards whose winner was among the candidates. The history baseline ranks by wins in the pair, then wins at the buyer. Row-level AUC is 0.88 against 0.78 for it. The pair's share of past wins is by far the strongest feature. Network features (Adamic-Adar, preferential attachment) add a little. About a quarter of winners are suppliers with no link to the buyer or the local market, and no candidate list can hold them.
- **The board's diamond, "current supplier likely to win again?"** The main earlier supplier wins again in 25% of test awards. The model's AUC is 0.76, against 0.68 for its past share alone (early test: 0.73 against 0.67). Step 9's TED-only model reached 0.77 on a narrower test set: only pairs whose earlier awards are on eForms.
- **2027 feed** (cutoff 2026-12-01, every pair step 9 scored with p12 ≥ 0.3):
  - 9,976 pairs: 5,833 **outstanding** (to step 4), 417 **incumbent renewal**, 3,726 below threshold but kept for the early-warning list (1,956 early warnings).
  - 95% of the 6,250 probable pairs have an incumbent.
  - The longer history moves 328 pairs between stages compared with step 9: 182 outstanding → incumbent renewal, and 146 the other way.
  - Of the probable pairs, 792 carry a central-framework flag, 129 a direct-award flag and 250 a recent national-portal call.
  - In the median probable pair, the top candidate's chance to win is only 0.19 (`p_new_supplier_wins` = 1 − that chance). Many medtech pairs spread their awards over many suppliers, so the ranked list is a shortlist, not a forecast of the winner.

### How it works

| Step | Script | What it does |
|---|---|---|
| 23 | `pipeline/incumbents.py` (`build_step3`) | <ul><li>**Filters:** flags each pair at the cutoff and backtests the flags on the 2025 probable pairs.</li><li>**Graph:** joins TED eForms winners (from Nov 2023) with OpenTender's suppliers (TED rows before Nov 2023, national rows all years). OpenTender buyers are linked to TED buyers with step 21's matcher; suppliers are normalised as in step 9.</li><li>**Link model:** one row per award × candidate supplier, with features from awards before the award's quarter: pair wins, share, recency and rank; buyer wins and groups won; buyer and supplier degree and their product (preferential attachment); 5-year market share and rank in country × group; supplier activity; Adamic-Adar on the country graph (all groups, and the group alone). XGBoost, as on the board (leaf-wise trees with 31 leaves, 300 rounds, row and column subsampling 0.8), seeds 0–2. sklearn's HistGradientBoosting with the same setup gave the same test scores to within 0.008. Training uses 90,000 sampled awards from 2019 to Aug 2025.</li><li>**Labels:** p12 < 0.5 → below threshold; main earlier supplier's p(win) ≥ 0.5 → incumbent renewal; else outstanding, with the top 10 likely suppliers.</li></ul> About 10 minutes; `python incumbents.build_step3 3000 1500` runs a quick trial on fewer awards. |
| 24 | `pipeline/dashboard.py` (`dashboard_data`) | Formerly `step3_page`, a self-contained HTML page. Step 3's calls, incumbents and likely suppliers are now browsed in the [React dashboard](dashboard/README.md), which `dashboard_data` feeds; a few seconds. |

Reads steps 6, 7, 9, 11, 16 and 21 and the challenge notices. Needs `rapidfuzz` (step 21) and `xgboost` (`.venv/bin/pip install xgboost`; on macOS also `brew install libomp`).

### Results files (`results/step3/`)

- `step3_tenders_2027.csv`: one row per pair with p12 ≥ 0.3, sorted by opportunity score. Step 9's columns, plus `stage`, `early_warning`, `incumbent_step3`, `incumbent_pair_wins`, `incumbent_months_since_win`, `p_incumbent_keeps_step3`, `likely_suppliers_top5` (name and p(win)), `n_candidate_suppliers`, `p_new_supplier_wins`, `flag_central_framework`, `flag_direct_award_route` and `flag_national_call_last_3m`.
- `step3_outstanding_to_step4.csv`: the outstanding rows, the hand-off to step 4.
- `step3_likely_suppliers_2027.csv`: the top 10 candidates per pair, with p(win), wins in the pair, wins at the buyer, market share and Adamic-Adar.
- `step3_summary.json`: the filter backtest, graph size, both splits with baselines and the incumbent check, and the feed counts. `link_model_feature_importance.csv`: permutation importance on the main test.

### Caveats

- **The probabilities are per supplier and do not add up to 1.** An award can have several winners (lots, multi-supplier frameworks), so the model scores each candidate on its own.
- **Supplier names are still only lightly normalised.** One company under two spellings, or a local subsidiary next to its parent, splits its history. This lowers both the incumbent's share and the top-k hit rates.
- **OpenTender's licence (CC BY-NC-SA) now reaches the step-3 output** through the supplier history. It is fine for the hackathon, not for a commercial product without a licence.
- **The central purchasing bodies are a hand-made list of name patterns** (28 patterns, 148 buyer spellings). Bodies with other names are missed, and the flag only says a central framework exists, not that this buyer uses it.
- **The 0.5 incumbent threshold is still the board's guess.** With a 25% keep rate it labels only 7% of probable pairs as renewals. A cost-based threshold (open question 1 in the spec) would change that number.

## National-only tenders and the missing whiteboard sources (steps 16–20)

The iteration-1 caveat on the whiteboard said the counts are "TED notices, not national-only tenders" and that "RRF, OpenTender, COCIR and EUDAMED are not pulled yet". Steps 16–20 pull all four and build a table of the medtech tenders that never reach TED. Steps 21–22 test them as model features.

### The short answer

- **National-only tenders are a large, separate market.** OpenTender holds 458,204 medtech records (CPV 331x, 3300) for 2017–2024 in 30 countries. **234,483 of them are national-only**, from 8,689 buyers. 3,935 of those buyers never appear in our TED pull at all, so the TED panel cannot see them.
- **Most are small or not open to bid.**
  - 90% of those with a value are below the EU threshold.
  - By procedure: 111,660 direct awards, 45,645 open calls, 30,322 framework call-offs, 18,784 invited procedures, 28,072 unknown.
  - For a supplier the 45,645 **open calls** are the directly winnable part. The direct awards and call-offs still show which buyers buy what, and when.
- **Coverage depends on the country.** OpenTender has national portal data only for some countries:

  | Country | Records 2017–24 | National-only | Open calls among them | National data |
  |---|---|---|---|---|
  | Italy | 117,103 | 103,048 | 4,902 | ANAC, all years |
  | Portugal | 120,006 | 64,362 | 6,528 | BASE, all years |
  | Spain | 59,532 | 38,292 | 10,079 | PLACSP (no links; matched against TED) |
  | Poland | 60,855 | 14,899 | 14,841 | to 2020 only |
  | Romania, Croatia, France, Slovenia, Hungary | 3,700–17,900 each | 840–2,917 each | | all years |
  | Latvia, Slovakia, Czechia, Switzerland, Austria, Ireland, Lithuania, Bulgaria, Estonia | | about 200–2,000 each | | some sources or years |
  | Nordics, Germany, Belgium, Netherlands, Greece, Luxembourg, Malta, Cyprus, Iceland | | about 0 | | TED only |

  So for the Nordics, Germany and the Benelux, national-only tenders stay unseen. Those countries need their own portals (e.g. Hilma, Doffin, DTVP).
- **TED matching is the hard part.** A national record is "national-only" if OpenTender did not take it from TED and either
  - it is below the EU threshold, or
  - TED has no notice from the same buyer for that CPV group within 45 days.

  The buyer + CPV + date matcher finds 96% of the records OpenTender took from TED. But it also "finds" a TED notice for 46% of below-threshold records, which are almost never on TED: big hospitals publish every few weeks. TED has no titles before eForms to tell two tenders apart. So the count is conservative above the threshold.
- **COCIR gives equipment age per country**, for the imaging and radiotherapy CPV groups (33111, 33113, 33114/33117, 33115, 33151):
  - **Imaging:** the shares under 5, 6–10 and over 10 years old.
    - CT, MRI, PET and interventional X-ray for 1998–2020 (2021 edition) and 2022 (2023 edition).
    - CT, MRI, PET/CT and mammography at the end of 2025 (2026 edition, published 24 Nov 2026).
    - Mammography covers 6 countries. The 2026 edition drops interventional X-ray, and part of its PET/CT data is confidential (24 countries, 14 of them partial).
  - **Radiotherapy (2025 edition):** linacs at the end of 2024, in bands of under 7, 7–10 and over 10 years.
  - **Ageing is easing.** EU CT units over 10 years old fell from 27% (2022) to 20% (2025), against COCIR's rule of at most 10%. The Baltics went from 55% to 27%, Croatia from 35% to 14%.
  - **Oldest CT in 2025:** Slovenia (34%), Slovakia (33%), Germany and Hungary (30%). France (5%) is the youngest.
  - **Oldest linacs:** Portugal (45% over 10 years), Ireland (44%), Germany (36%). These are replacement candidates for 33151.
  - It is a country-level prior, like iteration 1's imaging base, not a hospital-level trigger.
- **EUDAMED: actors yes, certificates no.**
  - The official Public EUDAMED API (DG SANTE data platform, no key) has 51,813 actors: 33,261 manufacturers, plus authorised representatives, importers and notified bodies, each with its SRN, status and country. These can be joined to TED award winners.
  - The certificate data (issued, suspended, withdrawn) is not in the official API. The public search site has it, but it answered our script with 429 and asked automated clients to use the official API. So certificates are not pulled. They would need a manual export.
- **RRF: 372 health care projects, but no usable amounts.**
  - The Commission's showcase lists 4,960 RRF and TSI projects. 461 mention health, and 372 are about health care itself (hospitals, primary care centres, equipment, digital health) in 26 countries. 196 of those concern equipment, imaging, surgery or hospitals.
  - Most are in Italy (55), Portugal (53), Croatia and Slovakia (35 each).
  - The EU contribution on a page is often the whole measure's budget, not the project's: €8.9 bn on every Polish B3.4.1 project, €7.9 bn on one Italian training course. 60% of pages show no amount. So amounts are kept but not used.
  - The showcase is a selection of projects, not the full list. It shows where health money went, not how much.

### How it works

| Step | Script | What it does |
|---|---|---|
| 16 | `pipeline/pull_sources.py` (`pull_opentender`) | Downloads OpenTender's yearly OCDS files per country from the OCP Data Registry (30 countries, 2016–2025; UK, EU institutions and OpenTender's TED copy left out). Keeps only medtech records, labels each by source (TED link or id / national portal link / none), and drops all contact points. About 10 minutes, 83 MB kept. |
| 17 | `pipeline/pull_sources.py` (`pull_eudamed`) | Pages through the official Public EUDAMED API's actors (1,000 per page). Keeps SRN, name, type, status, VAT number, country and town. Drops e-mails, phones, street addresses and the named regulatory-compliance person. |
| 18 | `pipeline/pull_sources.py` (`pull_rrf`) | Walks the Commission's RRF project pages (reforms-investments.ec.europa.eu, about 5,000 projects). Keeps those that mention health and opens each one for its measure, country, EU contribution and description. Marks the ones about health care itself and whether the amount is the project's or the measure's. Slow on purpose (5 s per request); about 3 hours, because the site rate-limits. |
| 19 | `pipeline/pull_sources.py` (`extract_cocir`) | Reads the COCIR imaging PDFs (2021, 2023, 2026) and the radiotherapy PDF (2025) into country × modality × year age shares and units per million. The 2021 and 2023 values come from the PDF text (4 rows that don't add up to about 100% are dropped). The 2026 and radiotherapy PDFs draw the country names as graphics, so their values were read from the rendered charts into two CSVs in `data_raw/cocir/`. The script stops unless every one of those values matches the PDF's own text layer and each row adds up to 98–102%. |
| 20 | `pipeline/panel.py` (`build_national_tenders`) | Normalises OpenTender buyers and CPV groups the same way as step 7, matches them to TED buyers (exact or token-set similarity ≥ 90 within the country), flags TED matches, EU threshold and procedure class, and writes the national-only table and summaries. |
| 21 | `pipeline/panel.py` (`build_new_signal_features`) | Builds the N_ (national history, 24-month gap), NF_ (12-month gap, sensitivity only), C_ (COCIR) and R_ (RRF) features for each panel row. About 1 minute. |
| 22 | `pipeline/call_model.py` (`test_new_signals`) | Adds each family to the full model and compares it with the two placebos, on both test years and five segments. About 10 minutes. |

Extra packages: `.venv/bin/pip install pypdf rapidfuzz pillow`.

**Data files:** `data/opentender_medtech.parquet` (all records, with flags), `data/national_tenders.parquet`, `data/eudamed_actors.parquet`, `data/cocir_age_profile.parquet`, `data/cocir_radiotherapy_age.parquet`, `data/cocir_density.parquet`, `data/rrf_health_projects.parquet`. **Summaries:** `results/national/` (coverage by country, national-only by country × year × procedure, by CPV group, and by buyer).

### Caveats

- **OpenTender is CC BY-NC-SA 4.0.** It is fine for the hackathon and research, but not for a commercial product without a separate licence. It ends in Dec 2024 (Italy in Mar 2024, Poland in Aug 2022), so it gives history, not the 2025–26 present.
- **Portugal's BASE and Italy's ANAC include every small purchase.** One Portuguese hospital alone has 11,182 national-only records, mostly direct awards. Use `proc_class` before counting them as calls.
- **The procedure classes come from national labels mapped by keyword** (e.g. "AFFIDAMENTO DIRETTO" → direct, "Concurso público" → open call). Spain's numeric codes follow the PLACSP code list (1 open, 3 negotiated without publication, 7 call-off, 9 simplified open). About 12% stay "unknown".
- **Values are often missing or estimates.** The threshold test uses the sub-central supplies threshold of each year (€209k–221k).
- **COCIR data comes from the makers' installed bases** (Canon, GE, Philips and Siemens, plus Fujifilm for mammography, and Accuray, Elekta and Varian for linacs). It is per country, not per hospital.
  - The 2021 tables are read assuming missing columns are the oldest years.
  - In the 2026 and radiotherapy editions the countries were matched to values by reading the charts. The values themselves are checked against the PDF text; the matching relies on the chart order.
  - In the 2026 edition Belgium includes Luxembourg (`BE+LU`) and Italy includes Malta (`IT+MT`).
- **Not done yet:**
  - national-only calls as part of the target, so the model also predicts national calls (coverage would rise above 67%);
  - EUDAMED actors joined to incumbents in the feed.

### Do the new sources help the model? (steps 21–22)

Step 21 turns the new data into features for every panel row. Step 22 adds each family to the full model (A + Bd + Br) and compares it with two placebos: random values per buyer, and random values per country and year. Scores are the gain in average precision (AP) and AUC over the full model, 12-month window, averaged over 3 seeds.

- **National-only history (N_)**: per buyer and CPV group, the national calls, direct awards and all national-only tenders in 3 years, and months since the last one.
  - It uses a **24-month gap**: only records from before cutoff − 24 months count. That is how old OpenTender's data (ending Dec 2024) will be at the 2027 feed's cutoff.
  - Each OpenTender buyer is linked to its single closest TED buyer: 3,253 panel buyers, 191,951 records, 13 countries.
- **COCIR age (C_)**: the country's share of CT, MRI and PET units over 10 years old and aged 6–10, and its change. Imaging rows only, each value from its publication date.
- **RRF health (R_)**: the country's health care projects on the showcase, and those about equipment or hospitals, while the RRF runs (Jul 2021 to Aug 2026), 0 outside.

Results on silent buyers (no medtech call in any group for 12 months) in countries with national data, where national history should matter most:

| Added to the full model | 2025 test, AP | 2025 test, AUC | 2022 test, AP | 2022 test, AUC |
|---|---|---|---|---|
| National history, 24-month gap | **+0.005** | **+0.012** | not measurable | not measurable |
| National history, 12-month gap (sensitivity) | +0.002 | +0.006 | **+0.010** | **+0.020** |
| COCIR age | +0.002 | −0.002 | −0.001 | 0.000 |
| RRF health projects | 0.000 | −0.002 | not measurable | not measurable |
| Placebo, per buyer | −0.007 | −0.008 | −0.002 | +0.002 |
| Placebo, per country and year | +0.002 | −0.002 | −0.002 | −0.005 |

- **National history helps where TED is blind.** It improves silent buyers in countries with national data, beyond both placebos. On all pairs the gain is about zero, because active buyers are already easy to predict.
- **The gain is small in absolute terms.** On these buyers AP is about 0.13, so +0.005 to +0.010 is a 4–8% relative gain.
- **The 2022 test cannot measure the 24-month version.** Its training cutoffs (2019–21) would need national data from before 2017, so the family is empty there.
- **Fresher data looks more valuable.** In the 2022 test the 12-month version gives the largest gain of any family so far, even though it only entered training at the last cutoff. In 2025 it came out smaller than the 24-month version, so the evidence is suggestive, not settled. It is the case for a live national feed for Italy, Portugal, Spain and Poland.
- **COCIR adds nothing.** The model already knows the country, and COCIR changes slowly within a country. It is better shown as context in the feed for imaging pairs.
- **RRF adds nothing either.** Per country it is one number switched on for 2021–26, which the model's country and time features already cover. The 2022 test can't measure it: its training cutoffs end before the RRF started. The RRF's real test is the gap after Aug 2026, which no test year covers yet. It is better used as a list of funded hospitals to match to buyers.
- Full table (all segments: all pairs, quiet, silent buyers, national data, imaging): `results/new_signals/new_signal_test.csv`.

### How it works

| Step | Script | What it does |
|---|---|---|
| 6 | `pipeline/pull_ted.py` (`pull_ted_buyers`) | Pulls TED medtech notices with buyer name and id, CPV, place, procedure, and eForms lot fields: contract start and end, duration, renewals, framework, winners, bid counts, value, EU funds. No contact details. About 1 hour, because TED rate-limits (3 threads). |
| 7 | `pipeline/panel.py` (`build_panel`) | Builds the panel. Each quarterly cutoff uses only notices published before it. The features: <ul><li>**A:** the clock: calls, interval, how overdue, anniversaries, contract ends, imaging 7–10 years ago, buyer size, country, CPV.</li><li>**Bd:** B from the data itself: PINs, modifications, direct awards, single bids, EU funds, framework.</li><li>**Br:** iteration 1's regional B, the three families that held up, as of t−2.</li></ul> |
| 8 | `pipeline/call_model.py` (`evaluate_call_model`) | Gradient boosting, comparing A, A + placebo, A + Bd, A + Br and A + Bd + Br. It adds family ablation and permutation importance. Splits: main (train 2019–2024, test 2025) and early (train 2019–2021, test 2022). Every training window closes before the test starts. |
| 9 | `pipeline/feed.py` (`build_feed`) | The incumbent model, the challenge check, and the 2027 feed (cutoff 2026-12-01). The feed's stages follow the whiteboard's standing guesses: <ul><li>p12 < 0.5 → dropped</li><li>p(incumbent keeps) ≥ 0.5 → "incumbent renewal", only reported</li><li>the rest → "outstanding", for supplier matching</li></ul> Step 23 replaces these stages with the full step 3. |

To rerun: `python -m venv .venv && .venv/bin/pip install pyarrow duckdb scikit-learn scipy matplotlib requests pandas`, then `python run.py data` and `python run.py models` (see "Code layout" at the top). `build_panel` takes about 5 minutes, `evaluate_call_model` about 30 and `build_feed` about 10.

### Results files (`results/buyer_level/`)

- `model_summary.json`: every score, for both splits, both windows, all pairs and quiet pairs. It also holds the incumbent model, the challenge check and the feed counts.
- `feature_importance.csv` and `feature_importance_top20.png` (blue A, orange Bd, green Br), and `family_ablation.csv`. `split_early/` holds the same for the 2022 test.
- The feeds, ranked by opportunity score (p12 × (1 − p(incumbent keeps))). Each row has the expected window, evidence, incumbent, single-bid rate and stage:
  - `feed_2027_probable.csv`: 6,250 pairs with p12 ≥ 0.5.
  - `feed_2027_early_warnings.csv`: 1,965 quiet pairs with p12 ≥ 0.3.
  - `feed_2027_challenge_buyers.csv`: 2,020 probable pairs whose buyer is in the challenge data.
  - `feed_2027_all_pairs.csv`: every pair scored.

### Caveats

- **Buyers are matched on country + normalised name**, because pre-eForms TED notices have no buyer id. Name variants of one buyer stay split (guess: a modest effect). 712 of the 833 challenge buyers with medtech calls match a TED buyer this way.
- **Expected windows are rules, not a model.** A contract end within 15 months sets the window, assuming a re-tender 3–9 months before expiry (industry guidance). Otherwise the buyer's usual interval sets it, ±3 months. About 1% of probable pairs get a window beyond 12 months.
- **Supplier names are only lightly normalised** (legal forms removed). One company can appear under several spellings, which makes "incumbent keeps" a little too low.
- **The 0.5 call threshold, the 0.5 incumbent threshold and the 0.3 early-warning cut are placeholders.** The first two come from the whiteboard's open questions, which nobody has answered yet.
- **Not built yet (at the time):** whiteboard steps 4 (supplier matching), 5 (TenderKG graph) and 6 (call brief), and a text model on PINs and documents. Step 4 is now in REVIEW.md, steps 5 and 6 in STEPS_5_6.md.

---

*The first version (region × year) follows.*

## The short answer

- **History (A) does almost all the work.** A region's medtech calls over the last three years predict next year's count well (R² 0.77 on 2024–25, Spearman 0.89).
- **B data adds a little to the count forecast, and more to spotting surges.** Adding all B features lifts R² from 0.771 to 0.776 on 2024–25, and from 0.896 to 0.935 on 2022–23. For "will this region surge (≥1.5× its 3-year average)?", B lifts AUC from 0.58 to 0.63 on 2024–25 (no gain on 2022–23).
- **The B families that hold up in both test periods** (gain over a placebo control):
  1. **Imaging and radiotherapy installed base** (CT, MRI, PET, gamma, radiotherapy units and exams per 100k, plus 3-year change): +0.011 R² (2024–25), +0.034 (2022–23).
  2. **Economy and fiscal room** (GDP per head, inflation, government balance and debt, unemployment): +0.006 and +0.036.
  3. **EU cohesion health investment** (2021–27 health infrastructure and equipment, selected projects by NUTS region): +0.004 (only exists from 2023 on).
- **Weak or no help:** total health spending and health capex (COFOG) and hospital-capacity levels. Once history is known, they mostly duplicate it.
- **PCA:** B compresses well. 10 components explain 82% of B's variance, and A plus PC1–10 does as well as A plus all 93 B features. PC2 (beds, discharges, circulatory deaths, a "hospital-heavy system" axis) and PC6 (population size against hospital capex per GDP) relate most to the A-model residual.
- **Check against the challenge sample:** model rankings of 2026 regions agree with the challenge data's own 2026 medtech calls at Spearman 0.44–0.47. The ceiling is about 0.48, because TED's own 2026 counts agree with the challenge sample only that much (the sample covers each region unevenly).

**What this means for the pipeline (guess):** use B as a *prior on where surges are likely* (ageing installed base, fiscal room, fresh EU health money), not as a replacement for the A cycle signal. The next big gain probably comes from buyer-level A signals (contract end dates, PINs) rather than more regional statistics.

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `pipeline/pull_ted.py` (`pull_ted_history`) | Pulls all TED notices with a CPV 33* code, Nov 2016 to Nov 2026 (804,573 notices) from the public TED API. It keeps only counting fields: no contact details. |
| 2 | `pipeline/pull_sources.py` (`pull_b_sources`) | Pulls the B data (51 series) from Eurostat, EU cohesion open data and the World Bank into `data/B_long.parquet`. |
| 3 | `pipeline/region.py` (`build_region_panel`) | Builds the NUTS2 region × year panel (347 regions, 2017–2026). It counts medtech calls (TED `cn-*` notices, CPV 331* or 33000000) and builds the A features (lags, awards 4–7 years back, PINs, long-run mean). B values are taken **as of year t−2** to avoid look-ahead, plus 3-year change versions (about 100 B columns). |
| 4 | `pipeline/region.py` (`region_relevance`) | Fits gradient boosting for A only, A + placebo, B only and A + B. Then runs permutation importance, mutual information (with the target and with the A-model residual), PCA on B, ablation by source family, and the surge AUC. `SPLIT=early` reruns it on 2019–21 → 2022–23. |
| 5 | `pipeline/region.py` (`region_outlook`) | Ranks regions against the challenge sample's 2026 calls and writes a 2027 outlook per region, next to the challenge data's own A signal (medtech lot contract ends 2026–28). |

To rerun: `pip install pyarrow duckdb scikit-learn scipy matplotlib requests`, then `python run.py pull_ted_history` and `python run.py region`. The pull takes about 25 minutes; the others take a few minutes.

## B sources used

| Family | Series | Level |
|---|---|---|
| Capacity | hospital beds (per 100k and total), physicians, nurses, inpatient discharges (Eurostat `hlth_rs_bdsrg2`, `hlth_rs_prsrg`, `hlth_co_disch2t`) | NUTS2 |
| Demography and health | population, share aged 65+, life expectancy, standardised death rates (all causes, cancer, circulatory) | NUTS2 |
| Economy | GDP per head (PPS), unemployment (NUTS2); inflation, government balance and debt (country) | mixed |
| Imaging installed base | CT, MRI, PET, gamma cameras, mammographs, radiotherapy units; CT/MRI/PET exams (`hlth_rs_medim`, `hlth_co_exam`) | country |
| Public spending | government health, hospital and medical-products spending and capex (COFOG `gov_10a_exp`); health expenditure by financing (`hlth_sha11_hf`); World Bank health spending | country |
| EU funds | cohesion 2021–27 health infrastructure, equipment, mobile and digital: selected projects by location (`7twf-r3rc`) and planned amounts (`hgyj-gyin`) | NUTS2 / country |

## Results files

- `results/B_feature_relevance.csv`: every B feature with MI, permutation importance and coverage, ranked. `results/B_feature_relevance_top20.png` charts the top 20.
- `results/B_family_ablation.csv`: the gain from each source family over A and over the placebo.
- `results/pca_components.csv`, `results/pca_loadings.csv`, `results/pca_scree.png`
- `results/model_summary.json`: all model scores. `results/split_early/` holds the same outputs for 2022–23.
- `results/challenge_2026_rank_check.csv`, `results/outlook_2027_by_region.csv`

## Caveats

- **TED counting changed in 2024.** Medtech calls jump from 16.5k (2023) to 31k (2025), most likely because of the eForms switch (Nov 2023) **(guess)**. This break makes the 2024–25 test harder, which is why both splits are reported.
- **Country-level B values look like a country label to the model.** Mutual information rewards that, so read MI rankings for country features with care. The placebo control (5 random region-constant columns) tells you how much a feature adds beyond just telling regions apart.
- **Counts are TED notices, not lots, and not national-only tenders.** Poland publishes very many notices, so it dominates the top of the 2027 outlook.
- **The 2027 outlook is rough.** Tree models can't forecast above the highest level they saw in training, and B is carried forward from 2024 **(guess: B moves slowly)**.
- **Not pulled:** the RRF scoreboard (served only through a Qlik websocket), OpenTender (site refuses automated access), COCIR equipment age (PDF reports only) and EUDAMED. These are candidates for iteration 2.
- Dataset terms: no procurement officers' contact data is used anywhere.
