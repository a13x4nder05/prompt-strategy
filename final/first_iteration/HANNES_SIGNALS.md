# Hannes's Predikt signals: do they help the call model?

*29 Nov 2026. Steps 26–27 (`pipeline/panel.py` `build_hannes_signal_features`, `pipeline/call_model.py` `test_hannes_signals`), results in `results/hannes_signals/` and `results/split_70_15_15/hannes_signals/`. Guesses are marked **(guess)**.*

Hannes built a separate model in `training-data/` (RESEARCH.md): an XGBoost classifier and an XGBoost survival model at buyer × 5-digit CPV level, on the challenge notices. This note checks how it fits with this pipeline, then rebuilds the signals his model adds on our panel and tests them in the same way as steps 13 and 22.

## The short answer

- **His models are not connected to this pipeline.** Nothing in `first_iteration/` reads `training-data/`. The data (28,524 challenge notices against 485,700 TED notices), the unit (5-digit CPV, national buyer IDs) and the target all differ.
- **His models can't be used as they are:**
  - **Classifier.** It scores 0.90 test AUC, but its negatives (102 pairs) are pairs that never called, and none of them is also a positive pair. So `B_hhi` alone gives 0.82 AUC and `B_single_bid` alone 0.69 (scored inverted): both just mark "has awards but never calls". This is the leak RESEARCH.md already found in `has_prior_award`. Positives are dated exactly 90, 180 or 365 days before a known call, and the test set is 94% positive, so its 0.99 average precision says little.
  - **Survival model.** It was trained on 30 rows (18 events), and every one of its 336 predictions is 0.0 with an infinite predicted time.
- **Most of his signals are already in our model under other names:**

  | His signal | Ours |
  |---|---|
  | PIN | `Bd_months_since_pin`, `Bd_pins_12m` |
  | cycle | `A_dueness`, `A_due_in_months` |
  | expiry / contract end | `A_months_to_contract_end` |
  | single bid | `Bd_single_bid_rate` |
  | modifications | `Bd_changes_12m` |
  | RRF | `R_` |
  | equipment age | `C_`, `A_imaging_7_10y` |
  | maintenance | `I_` |
  | recent award | `A_months_since_award` |

  `B_hhi` can't be rebuilt: TED has winner names only from Nov 2023, so no training cutoff before 2024 could see it.
- **Of the five signals that are new, only the regional cascade beats its placebo, and only on quiet pairs.** "Quiet pairs" are buyer × CPV group pairs with no call in the last 12 months. The table shows gains in average precision over the base model (A + all B), each next to the placebo of the same grain:

  | Family | 2025, all | 2025, quiet | 2022, all | 2022, quiet | 70/15/15, all | 70/15/15, quiet |
  |---|---|---|---|---|---|---|
  | **Regional cascade (HK)** | −0.0003 | **+0.0011** | +0.0017 | **+0.0039** | +0.0020 | **+0.0051** |
  | its placebo (country × group × year) | −0.0005 | −0.0011 | −0.0000 | +0.0004 | −0.0002 | +0.0007 |
  | Elections (HE) | +0.0002 | −0.0003 | +0.0000 | −0.0003 | +0.0001 | +0.0015 |
  | Fiscal quarter (HF) | +0.0009 | +0.0008 | +0.0001 | +0.0004 | −0.0005 | −0.0005 |
  | Health spending (HH) | −0.0005 | −0.0011 | −0.0020 | −0.0026 | −0.0016 | −0.0035 |
  | placebo (country × year) for HE, HF, HH | +0.0009 | −0.0009 | −0.0005 | −0.0002 | +0.0002 | +0.0006 |
  | MDR, as known then (HM) | +0.0020 | +0.0021 | −0.0031 | −0.0042 | +0.0002 | +0.0013 |
  | MDR, Hannes's fixed dates (HMh) | −0.0023 | −0.0021 | −0.0006 | −0.0005 | +0.0014 | +0.0044 |
  | placebo (group × year) for HM, HMh | +0.0006 | −0.0009 | −0.0007 | −0.0005 | −0.0008 | −0.0000 |
  | All five together | +0.0011 | +0.0004 | −0.0002 | +0.0007 | +0.0013 | +0.0030 |

  - **Cascade:**
    - On quiet pairs it beats its placebo by +0.002, +0.0035 and +0.0044 average precision in the three tests, and AUC rises by 0.001 each time.
    - That is about 1% of the quiet-pair score (0.357 → 0.360 in 2025). It is the same order as the PIN family or the institution features: real, but small.
    - On fully silent buyers it adds nothing.
  - **Elections and the fiscal quarter** move by about the same amount as their placebo, in both directions.
  - **Health spending lowers the score in every test.** This matches iteration 1, which had already dropped the spending family.
  - **Both MDR versions change sign between tests.** The MDR milestone is the same for every buyer in a group at a given date, so it works as a time trend: it helps where the test period happens to continue the trend and hurts where it doesn't.
  - Hannes's fixed 2026–2028 dates are a plain countdown at every cutoff since 2018, and they lose in 2025 and 2022.
- **What this means (guess):**
  - The cascade could go into the base model as a small Bd-style family. It was left out for now (29 Nov 2026), so the feed and steps 3–6 are unchanged.
  - The rest adds nothing the buyer clock doesn't already know.
  - The big misses are still fully silent buyers. None of these country- or group-level signals can tell which silent buyer will call.

## How it works

| Step | Code | What it does |
|---|---|---|
| 26 | `pipeline/panel.py` `build_hannes_signal_features` | Builds the five new families for every panel row (buyer × CPV group × quarter cutoff), each dated so a cutoff sees only what was known before it. Writes `data/panel_hannes_signals.parquet`. About 2 minutes. |
| 27 | `pipeline/call_model.py` `test_hannes_signals` | Base model = step 8's full model (A + Bd + Br). Adds each family, all five together, or a placebo of the same grain (5 random columns, constant per country × year, CPV group × year, or country × group × year). The 12-month target is scored over 3 seeds, under both schemes. Segments: all pairs, quiet pairs (no call in 12 months), quiet buyers (no medtech call in any group in 12 months). About 15 minutes per scheme. |

The families:

- **HE_ elections.**
  - Features: months since the last national election, within 6 or 12 months after it (Hannes's post-election freeze), and elections in the last 3 years.
  - Parliamentary election dates come from ParlGov (`data_raw/parlgov/view_election.csv`). It ends around 2022–23, so later elections, plus French and Cypriot presidential elections, are listed by hand in `ELECTIONS_EXTRA`.
  - Hannes's own election table is a 2026 snapshot (last and next election only), so it can't date past cutoffs.
  - No dates for MK, RS, ME, AL, MD, UA, GE or LI (1% of rows).
- **HF_ fiscal quarter.** From Hannes's `external_fiscal.csv`:
  - whether the spike quarter is the next 3 months, and the quarters until it
  - his multiplier
  - his `amp_q_pressure` flag
- **HM_ MDR, as known then.**
  - Months to the next MDR milestone as it stood at the cutoff:
    - date of application 26 May 2020
    - postponed (on 24 Apr 2020) to 26 May 2021
    - transition end 26 May 2024
    - extended on 20 Mar 2023 to end-2027 for group 3318 and end-2028 for the rest
  - The device-class split by CPV group is rough **(guess)**.
- **HMh_ MDR, Hannes's fixed dates.** His `MDR_DEADLINES`, mapped from his 5-digit CPVs to our groups. No value for 3300, 3312 or 3313.
- **HH_ health spending.** Level and 3-year growth of health spending, from iteration 1's region-year table (Eurostat SHA, government accounts, World Bank), already lagged two years. This is Hannes's `B_health_growth` as a time series, not his single 2024 snapshot.
- **HK_ regional cascade.** Hannes's `B_region_cascade`:
  - log of 1 + the number of calls in the same CPV group in the country, and in the buyer's NUTS2, over the last 3, 6 and 12 months
  - the 3-month count against the 12-month count
  - All buyers count, this one included. eForms re-versions are not counted as calls.

## Caveats

- **Hannes's fiscal multipliers were measured on the challenge notices (2024–26)**, which overlap the 2025 test. They are one number per country, so any leak is tiny, and the family adds nothing anyway.
- **The election list after ParlGov is typed by hand.** It covers EU, EEA and Swiss national elections up to Oct 2025; 2026 elections are not needed for these tests.
- **The tests use the 12-month target.** The fiscal quarter could matter more for a 3-month window, which this pipeline doesn't model.
- Nothing in `training-data/` was changed. Fixing his classifier would need two things: negatives drawn from the same pairs as the positives (RESEARCH.md's "PIN-then-nothing" and "mid-contract" ideas), and a forward target like ours: does this pair call within 12 months of this cutoff?

## Results files

- `results/hannes_signals/hannes_signal_test.csv` (asis: the 2025 and 2022 tests) and `results/split_70_15_15/hannes_signals/hannes_signal_test.csv`. Each has one row per test × segment × model: rows, base rate, AUC, average precision, precision in the top 500 per cutoff, and gains over the base model.
- Logs: `results/logs/<scheme>/test_hannes_signals.log`.
