# Silent buyers with national data (step 21) — preliminary, Italy

*28 Nov 2026. Italy only; Poland's national pull was still running. Results in `results/silent_buyers_italy/`.*

**Setup.** A silent buyer has a medtech event (on TED or nationally) in the last 6 years but no medtech call in the last 12 months. The target is whether it publishes a medtech call, TED or national, in the next 12 months. Buyers are keyed by Italian tax code (codice fiscale); pre-eForms TED notices get a code from a unique-name lookup. Data: ANAC CIG register 2018 to Oct 2026 (`19b_pull_italy_cig.py`) plus TED.

## Findings

- **TED misses most of these calls.** 77–89% of Italian silent buyers' next calls are national-only (`profile_country_year.csv`).
- **National history is the big gain.** The same model, fed TED + national history instead of TED only:

  | Test | AUC | Avg. precision | Base rate |
  |---|---|---|---|
  | 2025 | 0.63 → 0.75 | 0.10 → 0.14 | 3.8% |
  | 2022 | 0.59 → 0.77 | 0.17 → 0.22 | 7.6% |

- **The B families are not proven.** Random noise columns (`placebo_row`) gain +0.012 (2025) and +0.019 (2022) average precision, so any gain under about 0.02 is model noise. Buyer-bootstrap 90% intervals:
  - **Building / maintenance / IT and call-off / direct-award share (mode):** +0.02 in 2022, about 0 in 2025.
  - **All B together:** +0.043 in 2022 (interval +0.019 to +0.075), −0.006 in 2025.
  - **Delegation, contract ends, EU recovery funds (PNRR):** about 0. These fields are mostly empty before 2023, so the 2022 test can't measure them.
- **Buyers busy with framework call-offs and direct awards rarely open a call.** In 2025, 58% of silent buyers had national call-offs or direct awards in the last 12 months. Their call rate was 4.7%, against 8.1% for buyers silent everywhere.

## Next

1. Rerun step 21 with Poland once `pl_bzp_*` and `pl_inst_*` are complete (`16b_pull_poland_board.py`; rerun it to retry months without a `.done` file).
2. Get more test positives to narrow the intervals: test 2023 and 2024 too, and pool the test years.
3. Use buyer ID keys and the national notices in step 7, so the main feed sees national history.
