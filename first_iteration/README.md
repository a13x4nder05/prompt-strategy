# First iteration: which B data helps predict medtech tenders?

*Built 28 Nov 2026. A first version: numbers are indicative, guesses are marked **(guess)**.*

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
