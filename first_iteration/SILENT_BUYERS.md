# Silent buyers with national data (step 21)

*29 Nov 2026. Italy (ANAC CIG 2018 to Oct 2026) and Poland (BZP Jan 2021 to Nov 2026). Results in `results/silent_buyers/`; the Italy-only first run is in `results/silent_buyers_italy/`.*

**Setup.**
- **Silent buyer:** a buyer with a medtech event (TED or national) in the last 6 years but no medtech call in the last 12 months.
- **Target:** whether it publishes a medtech call, TED or national, in the next 12 months.
- **Buyer key:** official tax ID (Italian codice fiscale, Polish NIP). Pre-eForms TED notices get one from a name lookup, used only where the name maps to exactly one ID.
- **Test years:** 2022, 2023, 2024 and 2025. Poland joins from 2023, since its national data starts in 2021.
- **Uncertainty:** buyer-bootstrap 90% intervals; scores are the average of 5 models, each fit on 80% of the training buyers.

## Findings

- **TED misses most of these calls.** 77–89% of silent buyers' next calls are national-only, in both countries (`profile_country_year.csv`).
- **National history is the gain, every year.** The same model, fed TED + national history (`A`) instead of TED only (`A_ted`):

  | Test | Italy AUC | Italy AP | Poland AUC | Poland AP |
  |---|---|---|---|---|
  | 2022 | 0.59 → 0.77 | 0.17 → 0.22 | | |
  | 2023 | 0.62 → 0.75 | 0.13 → 0.24 | 0.61 → 0.61 | 0.29 → 0.31 |
  | 2024 | 0.58 → 0.74 | 0.10 → 0.23 | 0.59 → 0.66 | 0.23 → 0.31 |
  | 2025 | 0.62 → 0.74 | 0.12 → 0.14 | 0.57 → 0.63 | 0.27 → 0.33 |

  - **Median gain in average precision:** +0.073 for Italy and +0.059 for Poland.
  - **Intervals:** above zero in 2 of 4 years for Italy and 2 of 3 for Poland; the other years have the same sign with wider intervals.
- **B families, median gain in average precision over `A` across the test years:**

  | Family | Italy | Poland | Beats noise (IT / PL) |
  |---|---|---|---|
  | Building works, maintenance, IT (`inst`) | **+0.011** (AUC 0.748 → 0.763) | +0.001 | 4 of 4 / 2 of 3 |
  | Call-offs, direct awards, programme (`mode`) | −0.009 | +0.005 | 1 of 4 / 3 of 3 |
  | Delegation (`deleg`) | 0.000 | 0.001 | 1 of 4 / 1 of 3 |
  | Contract ends (`ends`) | 0.000 | 0.001 | 0 of 4 / 2 of 3 |
  | EU recovery fund (`pnrr`) | 0.000 | 0.000 | 0 of 4 / 1 of 3 |
  | Random noise (`placebo_row`) | +0.004 | +0.001 | |

  - **Italy's building, maintenance and IT tenders** are the only B family that beats noise every year. Its interval clears zero in just 1 of 4 years, so the gain is real but small.
  - **Poland's call-off and direct-award mix** is the second candidate; the rest add nothing.
  - **Delegation and recovery-fund fields** are mostly empty before 2023, so the earlier tests can't measure them.
- **Buyers busy with framework call-offs and direct awards rarely open a call.** In 2025, 58% of Italy's silent buyers had national call-offs or direct awards in the last 12 months. Their call rate was 4.7%, against 8.1% for buyers silent everywhere.

## What it means

- **For the pipeline:** a supplier who watches only TED misses most of what silent buyers do. Coverage beats clever signals: linking national portals by ID is worth far more than any B family tested here.
- **For August's model (TED target):** `25_test_live_national.py` tests the same live national history as a feature family in step 22's harness, next to OpenTender's N_ family.

## Caveats

- **Only 22% of national buyers link to a TED panel buyer.** They hold 93% of national events; the rest are small buyers TED has never seen.
- **Poland's history starts in 2021**, so its 2023 test has one year of national history.
- **The tests are small:** 100–700 positives per test year and country.
