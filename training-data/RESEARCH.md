# Predikt — MedTech Tender Prediction Research

*PromptHack 05 · Team Predikt*

---

## What we are building

A model that predicts whether a European public MedTech procurement tender will appear within a given time horizon (90 / 180 / 365 days), scored at the buyer × CPV level before the tender publishes. Output is a 1–5★ probability rating plus a 10th–90th percentile publication window.

---

## Dataset

**Source:** `notices.parquet` — 28,524 EU MedTech procurement notices from TED and 90 national portals across 32 countries, provided by Viran for PromptHack 05.

**Scope filter:** CPV prefixes 33100–33199 (medical devices, imaging, consumables, surgical, radiotherapy, anaesthesia, OR theatre).

**Privacy constraint:** buyer names and IDs only. Dataset terms forbid using procurement officers' contact details for outreach.

---

## Training data

**File:** `output/model_training_data.csv`  
**Shape:** 4,812 rows × 44 columns  

| Split | Count | Notes |
|---|---|---|
| Positives | 4,506 | 1,502 × each of 90d / 180d / 365d horizons |
| Negatives | 306 | Same horizon distribution |
| Class ratio | 15:1 | Use `scale_pos_weight=14` in XGBoost |

**Leakage check:** AUC of `eval_date` alone = **0.512** (0.5 = no information). Previously leaked at ~1.0 because all negatives were dated today; now fixed.

**Negative sampling fix:** negatives are sampled from `pos_eval_dates` pool (the same historical date distribution as positives), not from today.

---

## Signal architecture

### A-signals (primary triggers, 0–1)

| Signal | Source | What it measures |
|---|---|---|
| `A_pin` | notices.parquet | Prior Information Notice published within 180 days |
| `A_expiry` | notices.parquet | Contract expiry proximity (1 = expiring today, 0 = 730d+ out) |
| `A_cycle` | notices.parquet | Buyer's predicted next cycle (from inter-award interval CV) |
| `A_mdr` | hardcoded MDR schedule | EU MDR regulatory deadline proximity |
| `A_equip_age` | external_equipment_age_summary.csv | % imaging fleet over 10 years old (imaging CPVs only) |
| `A_contract_end_365` | notices.parquet | Contract end within 365 days (binary) |
| `A_contract_end_180` | notices.parquet | Contract end within 180 days (binary) |

### B-signals (amplifiers and dampeners, 0–1)

| Signal | Source | Direction |
|---|---|---|
| `B_single_bid` | notices.parquet awards | Amplifier — incumbent lock-in |
| `B_rrf_pressure` | external_rrf.csv | Amplifier — EU Recovery Fund spending pressure |
| `B_health_growth` | external_eurostat.csv | Amplifier — health spend YoY growth |
| `B_fiscal_spike` | external_fiscal.csv | Amplifier — Q4 / Q2 fiscal pressure multiplier |
| `B_maintenance` | notices.parquet | Amplifier — maintenance contract in past 12m |
| `B_election_freeze` | external_elections.csv | Dampener — post-election procurement freeze |
| `B_recent_award` | notices.parquet | Dampener — recently awarded (within 7 days) |
| `B_hhi` | notices.parquet awards | Amplifier — supplier concentration (single-vendor = 1.0) |
| `B_mod_count_12m` | notices.parquet | Dampener — modifications in past 12m (extending, not retendering) |
| `B_region_cascade_90` | notices.parquet | Amplifier — same CPV competitions in region in past 90 days |
| `B_region_cascade_180` | notices.parquet | Amplifier — 180-day window |
| `B_region_cascade_365` | notices.parquet | Amplifier — 365-day window |

### Temporal features

| Feature | What it captures |
|---|---|
| `eval_month` | Seasonality (1–12) |
| `mdr_deadline_within_365d` | MDR pressure flag |
| `mdr_past_deadline` | MDR already missed |
| `rrf_days_to_deadline` | Days until RRF N+2 deadline (Dec 2026) |
| `amp_q_pressure` | Fiscal pressure quarter flag |

### PCA components

12 PCA components (80% variance threshold) are appended as `PC1`–`PC12` for denoising. StandardScaler applied before PCA.

---

## Pipeline

```
notices.parquet
    └── extract_signal_features.py   →  signal_features.csv
           └── build_training_data.py  →  model_training_data.csv
```

**`extract_signal_features.py`** — extracts per-buyer-CPV features with time gating (no future data at eval_date). Builds four lookup tables:
- `hhi`: (buyer_key, cpv_prefix) → HHI score
- `mod_dates`: buyer_key → sorted list of modification dates
- `regional_idx`: (country, cpv_prefix) → sorted competition dates
- `contract_end_dates`: buyer_key → sorted list of contract end dates

**`build_training_data.py`** — merges signal_features.csv with external CSVs, engineers A/B signals, runs PCA, outputs model_training_data.csv.

---

## Model

**Algorithm:** XGBoost binary classification  
**`scale_pos_weight`:** 14 (15:1 class ratio)  
**CV scheme:** `GroupKFold` on `buyer_key` (prevents buyer-level leakage across folds)  
**Recommended additional CV:** time-based split (train 2016–2022, test 2023–2026) to validate that signals generalise to current market conditions

---

## Known issues

| Issue | Status |
|---|---|
| Negatives are still sparse (306 vs 4,506 positives) | Open — see improvements below |
| `has_prior_award` from colleague's dataset excluded | Confirmed leakage artifact: negatives are buyers-without-competition-notices, so `has_prior_award=1` by construction (r=−0.794) |
| No IVDR deadlines | Open |
| No framework agreement flag | Open |

---

## Validated improvements (ready to implement)

These are concrete changes to the training pipeline, not feature additions:

### 1. PIN-then-nothing negatives
Mine buyers who published a `prior_info` notice but no `competition` followed within 365 days. These are the best-quality negatives — buyer signalled intent, then didn't act. Expected yield: 200–400 rows.

```python
# In extract_signal_features.py
# For each prior_info, check if a competition followed within 365d (same buyer + CPV)
# Those that didn't → hard negatives with eval_date = pin_date
```

### 2. Mid-contract synthetic negatives
From award notices, extract contract start + typical duration per CPV. Buyers 180–540 days into a 4-year contract are structurally clean negatives — grounded in procurement law, not random sampling.

### 3. Time-based cross-validation
Add a second CV loop alongside GroupKFold:

```python
from sklearn.model_selection import TimeSeriesSplit
# Split on eval_date year
# Reveals whether signals generalise to 2023–2026 or just fit pre-COVID history
```

### 4. Sample weighting on hard examples
Use XGBoost's `sample_weight` to upweight surprising examples:

```python
surprise = abs(raw_signal_composite - label)
weights = 1.0 + surprise * 1.5
```

Focuses the decision boundary on the ambiguous 3–4★ probability range where commercial value is highest.

---

## Signals intentionally excluded

| Signal | Reason excluded |
|---|---|
| `has_prior_award` | Leakage: negatives = no competition = award-only by definition |
| Competitor names / pricing | Not predictive of *whether* a tender appears |
| `eval_date` as feature | Only valid as time-gating control; AUC check confirms no leakage |
| Contact details from notices | Dataset terms + privacy constraint |

**On market structure:** `B_hhi` and `B_single_bid` capture the one competitor-adjacent signal that genuinely affects probability — incumbent lock-in dampens retendering. `avg_bidders_per_lot` (number of bids from `tenders_received` field in awards) is the next candidate: markets with < 2 average bidders often extend rather than retender.

---

## External data sources

| File | Content | Used for |
|---|---|---|
| `external_eurostat.csv` | Health spend YoY by country | `B_health_growth` |
| `external_fiscal.csv` | Quarter spend multiplier by country | `B_fiscal_spike`, `amp_q_pressure` |
| `external_rrf.csv` | EU Recovery Fund health allocation (€bn) | `B_rrf_pressure`, `rrf_days_to_deadline` |
| `external_elections.csv` | Election dates + freeze dampener | `B_election_freeze` |
| `external_equipment_age_summary.csv` | % imaging equipment > 10yr by country | `A_equip_age` |

---

## Directory structure

```
training-data/
  raw/        notices.parquet
  external/   external_*.csv
  pipeline/   extract_signal_features.py
              build_training_data.py
              signal_features.csv
  output/     model_training_data.csv
              model_training_data_dict.csv
  archive/    (deprecated pipeline scripts and intermediate files)
  RESEARCH.md (this file)
```
