# New actors: who starts publishing medtech tenders?

*Built 29 Nov 2026. A first version. Numbers are out of sample. Interpretations are marked **(guess)**.*

**Question.** Can data flag an organisation that will soon publish its **first medtech call** (CPV 331* or 33000000) before it does? These are the "new actors" on the publishing side. A pair-level model like `first_iteration` step 8 cannot see them: it only scores buyer × CPV pairs that already have a history.

**Event.** An organisation publishes a medtech call after none in the previous 36 months (24 in Finland, whose history is shorter). Either it never published one before ("first ever"), or its last one was more than 36 months earlier ("returning").

## The short answer

- **New publishers are a big share of the market.** Each year about **one in three EU buyers that publish a medtech call on TED had published none in the previous 3 years** (32–39% in 2020–2025, about 1,100–1,400 organisations a year). In Italy (ANAC) it is 16–26%, in Finland (Hilma) 26–48%. This is the "third of calls from unknown buyers" that `first_iteration` could not cover.
- **Most are invisible beforehand.** Only **39% (EU TED), 44% (Italy) and 75% (Finland)** of new publishers appear in any of our sources before their first medtech call. The rest cannot be ranked with this data. Finland is high because Hilma holds every notice of every buyer.
- **Among the visible ones, a model ranks them clearly better than chance, and on TED clearly better than a frequency baseline.** Test results (last 15% of cutoffs, models refitted on train + validation), target "first medtech call within 12 months":

  | Arena | Test cutoffs | Candidates / positives | Base rate | Frequency baseline AP | Full model AP (90% CI) | Full model AUC | Precision, top 100 per quarter |
  |---|---|---|---|---|---|---|---|
  | EU (TED) | 2025-01 … 2025-10 | 55,426 / 1,880 | 3.4% | 0.056 | **0.125** (0.112–0.142) | 0.756 | **28%** (baseline 8%) |
  | Italy (ANAC) | 2025-04 … 2025-10 | 15,083 / 161 | 1.1% | **0.058** | 0.031 (0.023–0.042) | 0.772 | 5% (baseline 12%) |
  | Finland (Hilma) | 2022-04 … 2022-07 | 6,082 / 39 | 0.6% | 0.024 | **0.072** (0.043–0.136) | 0.913 | 5% (baseline 4%) |

  The frequency baseline ranks candidates by their number of notices of any kind in 36 months.
- **Signals that beat the placebo out of sample.** "Beats" means base + family scores higher than base + placebo on test average precision, with the lower end of a 90% cluster-bootstrap interval (over buyers) above 0. See `results/family_vs_placebo.csv`.

  | Signal family | EU TED | Italy | Finland |
  |---|---|---|---|
  | **Other medtech notices by the same buyer** (PINs / market consultations, award notices, direct awards, modifications, framework call-offs) | **yes**, +0.018 AP (0.010–0.027) | borderline, +0.014 (−0.001–0.029) | **yes**, +0.061 (0.007–0.131) |
  | **Dormant history** (had medtech calls more than 3 years ago, months since) | **yes**, +0.018 (0.010–0.026) | **yes**, +0.046 (0.021–0.078) | no (few returning) |
  | **Peers** (medtech calls in the buyer's country / NUTS2 in the last 12 months) | **yes**, +0.024 (0.016–0.033) | no | yes, +0.056 (0.002–0.125) |
  | **Organisation type from the name** (hospital, university, health authority / wellbeing county, municipality, …) and TED buyer type | **yes**, +0.011 (0.004–0.020) | no (and removing it costs 0.03) | **yes**, +0.054 (0.032–0.081) |
  | **National-portal medtech buying** (OpenTender, below or outside TED) | **yes**, +0.012 (0.005–0.019) | n/a | n/a |
  | **Other health CPVs** (health services 85*, pharma 336*, lab 38*/3369*) | n/a | n/a | **yes**, +0.032 (0.010–0.073) |
  | Health building works (45215*) | no, +0.004 (−0.002–0.009) | **yes**, +0.023 (0.008–0.040), mostly as a negative signal | no |
  | Medical-equipment maintenance (50421*) | no, +0.005 (−0.001–0.011) | no | no (too rare) |
  | Medical IT (48814*) | no | no | no |
  | EU funds on precursor notices / PNRR | no | no, +0.013 (−0.001–0.028) | n/a |

- **What the signals say (guess, from the univariate lifts in `results/*/univariate_lift_train.csv`):**
  - The best warning is **medtech activity that is not yet a call**. On TED, a buyer with a medtech PIN in the last 36 months is 3.3× as likely to publish its first call within a year, and one with a medtech direct award or award notice 2.5–2.7×. In Italy, buyers with medtech direct awards (*affidamento diretto*) are 9.4× as likely, and they account for half of the new publishers. Buyers using a central framework (call-offs) are 5.9× as likely. In Finland, a medtech PIN gives 33×.
  - **Returning buyers** (dormant for 3+ years) are 1.9× (EU) to 12× (Italy) as likely as other candidates, and are about a third of the visible events.
  - **Health organisations without a medtech history**: universities (36× in Italy, 7.6× in Finland, 1.8× in the EU), hospitals and health authorities.
  - **Health reforms create new publishers.** In Finland's test window, the new wellbeing services counties (*hyvinvointialue*, created for 2023) are 13 of the 32 new publishers: they published their first medtech call by mid-2023. The model ranks them only in the top 3–20% of about 3,000 candidates, not in the top 50, because they had almost no history yet. A registry of new public bodies would flag them directly. In Italy, one of Sardinia's ASLs re-created in 2022 is ranked 9th at the last cutoff.
  - **Health building works are weak.** On TED they lift the rate only 1.2–1.6×. In Italy most building-works candidates are municipalities, which rarely start buying medtech (lift 0.2). `building_projects/` studies this link at buyer × CPV level.
- **Top of the list.** At the last EU test cutoff (2025-10-01), **19 of the top 50** candidates published their first medtech call within 12 months, against a 3.2% base rate. Examples: SERGAS (Galicia), Consellería de Sanidade, Spitalul Clinic Avram Iancu Oradea, Stavanger kommune, Gerencia Sector Sanitario de Barbastro. In Italy only 1 of the top 50 did, in Finland 3 of 50 (`results/*/top_test_candidates.csv`).

**What this means for the pipeline (guess).**
- On TED, add a "new publisher" list next to the step-8 feed: candidates scored by this model, with the reason (PIN, direct award, dormant, health type, national activity). In the top 100 per quarter, about 28% are right, against 3% at random.
- In Italy the model does not beat the simple activity count. There, a plain rule ("buyers with medtech direct awards or call-offs but no own call for 3 years") is the better tool.
- More than half of new publishers are invisible in every source we have. Seeing them needs full-universe sources: all of a country's notices, as with Hilma, or registries of new public bodies and health reforms.

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `01_build_ot_records.py` | Reads OpenTender's raw OCDS files (first_iteration step 16, 2016–2025, 30 countries) into one medtech record per tender. Calls are dated at their first publication. Direct awards and call-offs are dated at the latest record date, when they became known. (Step 20 dates every record at its first publication, which would date an award at its call.) About 2 minutes. |
| 2 | `02_build_notices.py` | Builds one notice table per arena (below), with buyer names merged within a country: token-sort similarity ≥ 92 and the same numbers in the name ("nr 4" ≠ "nr 5"). The earliest name becomes the key. About 2 minutes. |
| 3 | `03_new_publishers.py eu\|it\|fi` | Builds the events and the quarterly cutoff panel, then runs the model test. EU about 60 minutes on the shared server (single-threaded), Italy about 15, Finland about 5. |
| 4 | `04_report.py` | Runs the cluster bootstrap of each family against the placebo, and writes the headline table and the named top candidates. |

Run with `OMP_NUM_THREADS=1` on a shared machine. Needs `rapidfuzz` (`.venv/bin/pip install rapidfuzz`). Shared helpers are in `common.py`: the split, model, metrics and bootstrap inputs. `jsonl_compat.py` reuses `first_iteration/code/jsonl_io.py`.

**Arenas and candidates.** At each quarterly cutoff, a candidate is any organisation seen in the arena before the cutoff that published no medtech call in the previous 36 (24) months. The precursor sources were pulled by CPV, never by buyer, so the candidate set is not chosen with hindsight.

| Arena | Target: medtech calls from | Organisations visible through | Cutoffs |
|---|---|---|---|
| EU | TED contract notices (first_iteration step 6, Nov 2016 – Nov 2026). UK left out | other TED medtech notices (PINs, awards, direct awards, modifications); TED health works / maintenance / medical-IT notices of all buyers (step 10); OpenTender national-portal medtech records | 2020-01 … 2025-10 (24) |
| Italy | ANAC CIG open, restricted and negotiated procedures (step 19b, 2018–2026), buyers keyed by fiscal code | medtech direct awards and framework call-offs, delegations to a central body, and ANAC health works / maintenance / IT CIGs of all buyers | 2021-01 … 2025-10 (20) |
| Finland | Hilma contract notices (`building_projects/data_raw/hilma_notices.jsonl`, 2018-03 … 2023-08), corrigenda and cancellations dropped | every Hilma notice of every buyer | 2020-04 … 2022-07 (10) |

**Features** (all from notices dated before the cutoff):
- **Base:** notices in 12 and 36 months, months known, months since the last notice, quarter, and country (EU).
- **Precursors:** health building works, maintenance, medical IT, and in Finland health services, pharma and lab. For each: counts in 12 and 36 months and months since the last one.
- **Medtech other notices:** PINs, awards, direct awards, modifications, call-offs, delegations.
- **Dormant:** earlier calls and months since the last one.
- **National portal (EU):** OpenTender records, calls and direct awards.
- **Name type:** 10 keyword flags in local languages, plus TED buyer legal type and main activity.
- **Peers:** country and NUTS2 medtech calls in 12 months.
- **Funds:** EU funds on TED precursors, PNRR and building value in Italy.
- **Placebo:** 3 random columns per buyer and 2 per country × year.

**Test (as first_iteration step 8).**
- **Split:** the cutoffs are split 70/15/15 in time order into train, validation and test. The split is purged, so every fitting window closes before the period it is scored on.
  - Validation scores come from a model fitted on train.
  - Test scores come from a model refitted on train + validation.
- **Model:** sklearn HistGradientBoosting with step 8's settings, 3 seeds. `min_samples_leaf` is 20 in Italy and Finland, where the signals are rare.
- **Comparisons:** a frequency baseline (no model); the base set; base + placebo; base + each family; the full set; the full set minus each family.
- **Metrics:** AUC, average precision, and precision in the top 100 and top 1,000 per cutoff (averaged over cutoffs).

## Results files (`results/`)

- `headline.csv`: test AP (90% bootstrap interval) and AUC for the baseline, base, base + placebo, all and all + placebo, per arena.
- `family_vs_placebo.csv`: per arena and family, the gain from adding the family (against placebo) and from removing it (against all), each with its interval and a `beats_placebo` flag.
- `<arena>/scores.csv` (mean over seeds, with gains over base, placebo and all) and `scores_by_seed.csv`: every set, on validation and test.
- `<arena>/summary.json`: config, split, events by year and subtype, new publishers per calling buyer, and coverage (share of events seen before).
- `<arena>/coverage_by_cutoff.csv`, `univariate_lift_train.csv` (rate with and without each signal, train cutoffs only), `permutation_importance_test.csv`, `top_test_candidates.csv` (top 50 at the last test cutoff, with names and outcome).
- The derived tables (`data/`) and the per-row predictions are not in git. Steps 1–3 rebuild them.

## Caveats

- **Small test sets outside TED.** Italy's test has 161 positives and Finland's 39. Their intervals are wide, and Finland's test covers only two cutoffs from 2022. In Italy the full model ranks well by AUC (0.77) but worse than the plain activity count by AP and top-100 precision. The model is not worth using there yet.
- **Coverage is the main limit.** 61% of TED new publishers and 56% of Italy's have no earlier notice in our sources. The scores say nothing about them.
- **"New" depends on name matching outside Italy.** A renamed buyer, or a department publishing under its own name, counts as a new publisher, which inflates the events. The 92-similarity merge catches spelling variants but not real renames (e.g. hospital mergers). TED's switch to eForms (Nov 2023) changed how buyer names are written. Events rose about 17% in 2024, and some of that may be naming **(guess)**.
- **History windows are short.** TED buyer history starts in Nov 2016, so "first ever" means "first since Nov 2016 at least". Italy's starts in 2018 and Finland's in March 2018. OpenTender national data ends in Dec 2024 (Poland in Aug 2022), so in 2025 that family is stale, as it would be in production.
- **What a call is differs by arena:** a TED contract notice; an ANAC open, restricted or negotiated procedure (direct awards and call-offs count as signals, not events); a Hilma contract notice (national notices included).
- **OpenTender is CC BY-NC-SA.** That is fine for the hackathon, not for a product without a licence.

## Not done yet

- **A second kind of new actor:** an existing publisher entering a new CPV group (its first call in a group). It can be built on the step 7 panel.
- **Poland's e-Zamówienia** (2021–2026, buyers keyed by tax id): its history is too short for a 36-month lookback with a time split. It could be added with a 24-month lookback.
- **Registries of new public bodies and health reforms** (new ASLs, Finnish wellbeing services counties, hospital mergers), to see the invisible 56–61%.
- **Losing bidders.** No source we pulled keeps them (OpenTender keeps only bid counts). Not needed for the publisher question.
- An earlier draft of this folder looked at new *suppliers* (first award in a market, EUDAMED registrations). It was dropped when the question was clarified to mean new publishers.
