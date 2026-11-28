# First iteration: which B data helps predict medtech tenders?

*Built 28 Nov 2026. A first version: numbers are indicative, guesses are marked **(guess)**.*

## Refinement: from regions to buyers (steps 6–9)

The first version below counted calls per NUTS2 region and year. The whiteboard ("Tender Foresight Pipeline") and Viran's brief ("spot demand before the tender is published") need something a company can act on: **which buyer will publish a call in which CPV group, and when**. The refinement rebuilds the model at that level and adds whiteboard step 3 (filter and incumbents) and an output feed.

**Unit:** buyer × 4-digit medtech CPV group (331x, 3300) × quarter, 2018–2026. **Target:** the buyer publishes a medtech call in that group within 6 or 12 months. **History:** 490,316 medtech TED notices, Nov 2016 to Nov 2026, pulled again with the buyer and the eForms contract fields kept: 48,521 buyer × CPV pairs, 16,601 buyers.

### The short answer

- **The buying clock (signal A) predicts well.** On 2025 (trained on 2019–2023, 12-month window): AUC 0.89, average precision 0.73 against a 21% base rate. 96% of each quarter's top 1,000 pairs did publish a call. A simple "who bought most in 3 years" baseline reaches AUC 0.82 and average precision 0.62.
- **The useful part is the quiet pairs.** These are pairs with no call in the last 12 months. Frequent buyers are easy to predict, but a company gains most from a call nobody expects. On quiet pairs the base rate is 9%:

  | | AUC | Avg. precision | Precision, top 1,000 |
  |---|---|---|---|
  | Frequency baseline | 0.66 | 0.16 | 0.23 |
  | Signal A | 0.82 | 0.35 | 0.48 |

  The pre-eForms test (2022) gives the same picture: on quiet pairs, A has AUC 0.79 and average precision 0.32.
- **Signal B adds little, and mostly on quiet pairs.** All B together lifts quiet-pair AUC by 0.006 (2025) and 0.009 (2022), where a placebo adds nothing. On all pairs it changes nothing.
  - **PINs and market consultations** are the only B family with a gain in both splits (+0.0013 and +0.0001 average precision). `Bd_months_since_pin` is the top B feature.
  - **Modifications, direct awards, single bids, EU funds, framework:** about zero.
  - **Iteration 1's regional B** (imaging base, economy, cohesion money): −0.004 overall, so at buyer level it is only a weak prior for quiet pairs.
- **eForms contract end dates help (+0.003 average precision)**, but they only exist on notices since about Nov 2023, and for 28–38% of pairs.
- **The strongest single feature is the buyer's total medtech calls in the last 12 months.** Activity anywhere at the buyer predicts activity in each group.
- **Coverage is the main limit.** Only 67% of the calls in a 12-month window come from a buyer × CPV pair the panel already knew. The other third are buyers or categories with no TED history in 6 years. A pair-level model can't see those; they need text or plan signals (whiteboard step 2, A4).
- **Incumbents (whiteboard step 3, OECD OPSI approach):**
  - The pair's main earlier supplier wins the next award only 26% of the time.
  - A buyer-supplier network model predicts when it does with AUC 0.77, against 0.69 for the supplier's past share alone.
  - In the feed, 386 of 6,224 probable calls are labelled "incumbent renewal".
- **Single bids are common.** The median probable pair had a single bid in 55% of its past awards, which matches the 40% single-bid rate in the challenge data. This is the "be early, be the only bidder" opportunity from the notes.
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

### How it works

| Step | Script | What it does |
|---|---|---|
| 6 | `code/06_pull_ted_buyer_history.py` | Pulls TED medtech notices with buyer name and id, CPV, place, procedure, and eForms lot fields: contract start and end, duration, renewals, framework, winners, bid counts, value, EU funds. No contact details. About 1 hour, because TED rate-limits (3 threads). |
| 7 | `code/07_build_buyer_panel.py` | Builds the panel. Each quarterly cutoff uses only notices published before it. The features: <ul><li>**A:** the clock: calls, interval, how overdue, anniversaries, contract ends, imaging 7–10 years ago, buyer size, country, CPV.</li><li>**Bd:** B from the data itself: PINs, modifications, direct awards, single bids, EU funds, framework.</li><li>**Br:** iteration 1's regional B, the three families that held up, as of t−2.</li></ul> |
| 8 | `code/08_buyer_model.py` | Gradient boosting, comparing A, A + placebo, A + Bd, A + Br and A + Bd + Br. It adds family ablation and permutation importance. Splits: main (train 2019–2024, test 2025) and early (train 2019–2021, test 2022). Every training window closes before the test starts. |
| 9 | `code/09_incumbents_and_feed.py` | The incumbent model, the challenge check, and the 2027 feed (cutoff 2026-12-01). The feed's stages follow the whiteboard's standing guesses: <ul><li>p12 < 0.5 → dropped</li><li>p(incumbent keeps) ≥ 0.5 → "incumbent renewal", only reported</li><li>the rest → "outstanding", for supplier matching</li></ul> |

To rerun: `python -m venv .venv`, then `pip install -r requirements.txt` with that venv's pip (`.venv/bin/pip` on macOS/Linux, `.venv\Scripts\pip` on Windows), then run steps 6–9 from `code/`. Step 7 reads TED only by default; `PANEL_NATIONAL=1` also reads the national portal pulls (see the caveats in `notice_files()`). Step 7 takes about 4 minutes, step 8 about 30 and step 9 about 10.

### Results files (`results/buyer_level/`)

- `model_summary.json`: every score, for both splits, both windows, all pairs and quiet pairs. It also holds the incumbent model, the challenge check and the feed counts.
- `feature_importance.csv` and `feature_importance_top20.png` (blue A, orange Bd, green Br), and `family_ablation.csv`. `split_early/` holds the same for the 2022 test.
- The feeds, ranked by opportunity score (p12 × (1 − p(incumbent keeps))). Each row has the expected window, evidence, incumbent, single-bid rate and stage:
  - `feed_2027_probable.csv`: 6,224 pairs with p12 ≥ 0.5.
  - `feed_2027_early_warnings.csv`: 1,972 quiet pairs with p12 ≥ 0.3.
  - `feed_2027_challenge_buyers.csv`: 2,001 probable pairs whose buyer is in the challenge data.
  - `feed_2027_all_pairs.csv`: every pair scored.

### Caveats

- **Buyers are matched on country + normalised name**, because pre-eForms TED notices have no buyer id. Name variants of one buyer stay split (guess: a modest effect). 712 of the 833 challenge buyers with medtech calls match a TED buyer this way.
- **Expected windows are rules, not a model.** A contract end within 15 months sets the window, assuming a re-tender 3–9 months before expiry (industry guidance). Otherwise the buyer's usual interval sets it, ±3 months. About 1% of probable pairs get a window beyond 12 months.
- **Supplier names are only lightly normalised** (legal forms removed). One company can appear under several spellings, which makes "incumbent keeps" a little too low.
- **The 0.5 call threshold, the 0.5 incumbent threshold and the 0.3 early-warning cut are placeholders.** The first two come from the whiteboard's open questions, which nobody has answered yet.
- **Not built yet:** whiteboard steps 4 (supplier matching), 5 (TenderKG graph) and 6 (call brief), and a text model on PINs and documents.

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
| 1 | `code/01_pull_ted_history.py` | Pulls all TED notices with a CPV 33* code, Nov 2016 to Nov 2026 (804,573 notices) from the public TED API. It keeps only counting fields: no contact details. |
| 2 | `code/02_pull_B_sources.py` | Pulls the B data (51 series) from Eurostat, EU cohesion open data and the World Bank into `data/B_long.parquet`. |
| 3 | `code/03_build_panel.py` | Builds the NUTS2 region × year panel (347 regions, 2017–2026). It counts medtech calls (TED `cn-*` notices, CPV 331* or 33000000) and builds the A features (lags, awards 4–7 years back, PINs, long-run mean). B values are taken **as of year t−2** to avoid look-ahead, plus 3-year change versions (about 100 B columns). |
| 4 | `code/04_feature_relevance.py` | Fits gradient boosting for A only, A + placebo, B only and A + B. Then runs permutation importance, mutual information (with the target and with the A-model residual), PCA on B, ablation by source family, and the surge AUC. `SPLIT=early` reruns it on 2019–21 → 2022–23. |
| 5 | `code/05_challenge_check_and_2027_outlook.py` | Ranks regions against the challenge sample's 2026 calls and writes a 2027 outlook per region, next to the challenge data's own A signal (medtech lot contract ends 2026–28). |

To rerun: `pip install pyarrow duckdb scikit-learn scipy matplotlib requests`, then run steps 1–5 from `code/`. Step 1 takes about 25 minutes; the others take a few minutes.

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
