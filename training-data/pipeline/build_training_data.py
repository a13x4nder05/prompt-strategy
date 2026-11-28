#!/usr/bin/env python3
"""
build_training_data.py
Produces model_training_data.csv — the single clean file for model training.

Reads from:  signal_features.csv  (clean base, leak-fixed negatives)
             external_*.csv        (eurostat, rrf, elections, equipment age)

Writes:      model_training_data.csv
             model_training_data_dict.csv  (column descriptions)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import json

ROOT = "/mnt/c/Users/hanne/prompt-strategy/training-data"
BASE = f"{ROOT}/pipeline"   # signal_features.csv lives here after extract step
EXT  = f"{ROOT}/external"
OUT  = f"{ROOT}/output"

# ── 1. Load base ───────────────────────────────────────────────────────────────
print("Loading signal_features.csv...")
df = pd.read_csv(f"{BASE}/signal_features.csv")  # produced by extract_signal_features.py
print(f"  {len(df):,} rows | pos={( df['label_tender_appeared']==1).sum()} neg={(df['label_tender_appeared']==0).sum()}")

# ── 2. Load external data ──────────────────────────────────────────────────────
print("Loading external data...")

eurostat  = pd.read_csv(f"{EXT}/external_eurostat.csv")
fiscal    = pd.read_csv(f"{EXT}/external_fiscal.csv")
rrf       = pd.read_csv(f"{EXT}/external_rrf.csv")
elections = pd.read_csv(f"{EXT}/external_elections.csv")

# Equipment age: aggregate summary → country level
eq_raw = pd.read_csv(f"{EXT}/external_equipment_age_summary.csv")
eq_raw["_wpct"] = eq_raw["pct_equipment_over_10yr"] * eq_raw["total_awards_2015_2018"]
equip = (eq_raw.groupby("buyer_country")
         .apply(lambda g: pd.Series({
             "pct_imaging_over_10yr": g["_wpct"].sum() / g["total_awards_2015_2018"].sum()
         }))
         .reset_index()
         .rename(columns={"buyer_country": "country"}))

# Fix Eurostat Greece code
eurostat["country"] = eurostat["country"].replace("EL", "GR")

# ── 3. Merge external signals ──────────────────────────────────────────────────
print("Merging external signals...")
df = df.merge(eurostat[["country", "yoy_change_1yr"]], on="country", how="left")
df = df.merge(fiscal[["country", "q_spike_multiplier"]], on="country", how="left")
df = df.merge(
    rrf[["country", "rrf_health_eur_bn"]].rename(columns={"rrf_health_eur_bn": "rrf_health_bn"}),
    on="country", how="left")
df = df.merge(elections[["country", "election_dampener"]], on="country", how="left")
df = df.merge(equip[["country", "pct_imaging_over_10yr"]], on="country", how="left")

# ── 4. Engineer A-signals  (0–1, higher = stronger trigger) ───────────────────
print("Engineering A-signals...")

IMAGING_CPV = {"33110", "33111", "33112", "33113", "33115"}

def to_signal(days, max_days):
    """Days-until → 0-1. Closer = higher. Null/past = 0."""
    if pd.isna(days) or days <= 0:
        return 0.0
    return float(np.clip(1.0 - days / max_days, 0, 1))

df["A_pin"]       = df["signal_pin_days"].apply(lambda x: 1.0 if pd.notna(x) and x < 180 else 0.0)
df["A_expiry"]    = df["signal_expiry_days"].apply(lambda x: to_signal(x, 730))
df["A_cycle"]     = df["signal_cycle_days"].apply(lambda x: to_signal(x, 540))
df["A_mdr"]       = df["signal_mdr_days"].apply(
    lambda x: to_signal(x, 730) if (pd.notna(x) and x > 0) else 0.0)
df["A_equip_age"] = np.where(
    df["cpv_prefix"].isin(IMAGING_CPV),
    df["pct_imaging_over_10yr"].fillna(20) / 100.0,
    0.0)

# ── 5. Engineer B-signals (amplifiers and dampeners) ──────────────────────────
print("Engineering B-signals...")

df["B_single_bid"]     = df["amp_single_bid"].fillna(0).astype(float)
df["B_rrf_pressure"]   = df["rrf_health_bn"].fillna(0).clip(upper=20) / 20.0
df["B_health_growth"]  = df["yoy_change_1yr"].fillna(0).clip(-2, 2) / 2.0
df["B_fiscal_spike"]   = (df["q_spike_multiplier"].fillna(1.0) - 1.0).clip(0, 1)
df["B_maintenance"]    = df["amp_maintenance_buyer"].fillna(0).astype(float)
df["B_election_freeze"]= df["election_dampener"].fillna(0) / 3.0
df["B_recent_award"]   = df["amp_days_since_award"].apply(
    lambda x: float(np.clip(1 - x / 365, 0, 1)) if pd.notna(x) else 0.0)

# ── Step 1: New features from pipeline (HHI, modifications, regional) ─────────
# HHI: supplier concentration 0–1; impute 0 (no history = unknown, treated as low lock-in)
df["B_hhi"]              = df["hhi"].fillna(0.0)
# Modifications: dampener — high mods = extending, not retendering
df["B_mod_count_12m"]    = df["modification_count_12m"].fillna(0).clip(upper=5) / 5.0
# Contract end binary (complement to continuous A_expiry)
df["A_contract_end_365"] = df["contract_end_in_365d"].fillna(0).astype(float)
df["A_contract_end_180"] = df["contract_end_in_180d"].fillna(0).astype(float)
# Regional cascade: normalise by log1p so outlier regions don't dominate
df["B_region_cascade_90"]  = np.log1p(df["region_same_cpv_90d"].fillna(0))
df["B_region_cascade_180"] = np.log1p(df["region_same_cpv_180d"].fillna(0))
df["B_region_cascade_365"] = np.log1p(df["region_same_cpv_365d"].fillna(0))

# ── 6. Keep temporal features (pre-computed inline, no redundant pairs) ────────
# Drop: eval_quarter, days_to_year_end, days_since_year_start (r>0.95 with eval_month)
# Drop: mdr_deadline_within_180d (r=0.75 with 365d version)
# Keep: eval_month, days_to_year_end → actually keep days_to_year_end (more intuitive)
# Keep: mdr_deadline_within_365d, mdr_past_deadline, rrf_days_to_deadline
TEMPORAL_KEEP = [
    "eval_month",          # seasonality
    "mdr_deadline_within_365d",
    "mdr_past_deadline",
    "rrf_days_to_deadline",
    "amp_q_pressure",      # fiscal quarter flag
]

# ── 7. Assemble feature matrix ─────────────────────────────────────────────────
A_COLS = ["A_pin", "A_expiry", "A_cycle", "A_mdr", "A_equip_age",
          "A_contract_end_365", "A_contract_end_180"]
B_COLS = ["B_single_bid", "B_rrf_pressure", "B_health_growth",
          "B_fiscal_spike", "B_maintenance", "B_election_freeze", "B_recent_award",
          "B_hhi", "B_mod_count_12m",
          "B_region_cascade_90", "B_region_cascade_180", "B_region_cascade_365"]
ALL_SIGNAL_COLS = A_COLS + B_COLS + TEMPORAL_KEEP

print(f"\nFeature matrix: {len(df)} rows × {len(ALL_SIGNAL_COLS)} signals")

X_df = df[ALL_SIGNAL_COLS].fillna(0)
X    = X_df.values.astype(float)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 8. PCA ─────────────────────────────────────────────────────────────────────
print("Running PCA...")
pca_full = PCA(n_components=len(ALL_SIGNAL_COLS))
pca_full.fit(X_scaled)

cum = np.cumsum(pca_full.explained_variance_ratio_)
n_pc = int(np.argmax(cum >= 0.80)) + 1
print(f"  {n_pc} components for 80% variance")

for i, (e, c) in enumerate(zip(pca_full.explained_variance_ratio_[:n_pc], cum[:n_pc])):
    print(f"  PC{i+1}: {e*100:.1f}%  (cum {c*100:.1f}%)")

pca_keep = PCA(n_components=n_pc)
X_pca    = pca_keep.fit_transform(X_scaled)
pc_cols  = [f"PC{i+1}" for i in range(n_pc)]

# ── 9. Assemble final dataset ──────────────────────────────────────────────────
ID_COLS  = ["buyer_key", "buyer_name", "country", "cpv_prefix", "eval_date", "horizon_days"]
LBL_COLS = ["label_tender_appeared", "label_tender_date"]

out = df[ID_COLS + ALL_SIGNAL_COLS + LBL_COLS].copy()
for i, col in enumerate(pc_cols):
    out[col] = X_pca[:, i]

out_path = f"{OUT}/model_training_data.csv"
out.to_csv(out_path, index=False)

# ── 10. Data dictionary ────────────────────────────────────────────────────────
dict_rows = []
dict_rows += [
    {"column": "buyer_key",       "type": "id",      "description": "Buyer identifier (buyer_id or buyer_name)"},
    {"column": "buyer_name",      "type": "id",      "description": "Buyer organisation name"},
    {"column": "country",         "type": "id",      "description": "ISO 3166-1 alpha-2 country code"},
    {"column": "cpv_prefix",      "type": "id",      "description": "First 5 digits of CPV code (MedTech category)"},
    {"column": "eval_date",       "type": "id",      "description": "Date at which features are evaluated (no future data used)"},
    {"column": "horizon_days",    "type": "id",      "description": "Days before competition notice (90/180/365 for positives, same distribution for negatives)"},
    {"column": "A_pin",           "type": "A-signal","description": "Prior Information Notice published within 180 days (1=yes, 0=no)"},
    {"column": "A_expiry",        "type": "A-signal","description": "Contract expiry proximity 0–1 (1=expiring today, 0=730+ days out)"},
    {"column": "A_cycle",         "type": "A-signal","description": "Buyer procurement cycle signal 0–1 (predicted next tender proximity)"},
    {"column": "A_mdr",           "type": "A-signal","description": "MDR regulatory deadline proximity 0–1 (1=imminent, 0=730+ days or no deadline)"},
    {"column": "A_equip_age",     "type": "A-signal","description": "% of imaging fleet >10yr old (imaging CPVs only, else 0)"},
    {"column": "B_single_bid",    "type": "B-amplifier","description": "Buyer has at least one single-bid award in this CPV (1=yes)"},
    {"column": "B_rrf_pressure",  "type": "B-amplifier","description": "RRF health allocation normalised 0–1 (€20B max scale)"},
    {"column": "B_health_growth", "type": "B-amplifier","description": "Eurostat health spend YoY growth, normalised −1 to +1"},
    {"column": "B_fiscal_spike",  "type": "B-amplifier","description": "Fiscal quarter spike multiplier minus 1, clipped 0–1"},
    {"column": "B_maintenance",   "type": "B-amplifier","description": "Buyer issued a maintenance contract in past 12m (1=yes)"},
    {"column": "B_election_freeze","type":"B-dampener","description": "Post-election procurement freeze risk 0–1 (from elections CSV)"},
    {"column": "B_recent_award",  "type": "B-dampener","description": "Recently awarded contract dampener 0–1 (1=awarded within 7 days)"},
    {"column": "A_contract_end_365","type":"A-signal","description":"Contract expiry within 365 days (binary, 1=yes)"},
    {"column": "A_contract_end_180","type":"A-signal","description":"Contract expiry within 180 days (binary, 1=yes)"},
    {"column": "B_hhi",           "type": "B-amplifier","description":"Supplier HHI 0–1 for this buyer+CPV (1=single vendor lock, 0=no history)"},
    {"column": "B_mod_count_12m", "type": "B-dampener","description":"Modification count in past 12m normalised 0–1 (5+ mods = 1.0)"},
    {"column": "B_region_cascade_90", "type":"B-amplifier","description":"log1p regional same-CPV competitions in past 90 days"},
    {"column": "B_region_cascade_180","type":"B-amplifier","description":"log1p regional same-CPV competitions in past 180 days"},
    {"column": "B_region_cascade_365","type":"B-amplifier","description":"log1p regional same-CPV competitions in past 365 days"},
    {"column": "eval_month",      "type": "temporal","description": "Month of evaluation date (1–12), captures seasonality"},
    {"column": "mdr_deadline_within_365d","type":"temporal","description":"MDR deadline falls within 365 days of eval_date (1=yes)"},
    {"column": "mdr_past_deadline","type":"temporal","description": "MDR deadline already passed at eval_date (1=yes)"},
    {"column": "rrf_days_to_deadline","type":"temporal","description":"Days until RRF N+2 spending deadline (null if not RRF country)"},
    {"column": "amp_q_pressure",  "type": "temporal","description": "Fiscal pressure quarter flag: 1 if eval_date is in Q4 (CZ/HR/ES/SE/SK) or Q2 (FI)"},
]
for col in pc_cols:
    dict_rows.append({"column": col, "type": "PCA", "description": f"PCA component {col} — denoised signal composite"})
dict_rows += [
    {"column": "label_tender_appeared","type":"label","description":"1 = competition notice published within horizon_days, 0 = never competed"},
    {"column": "label_tender_date",    "type":"label","description":"Actual competition publication date (null for negatives)"},
]

dd = pd.DataFrame(dict_rows)
dd.to_csv(f"{OUT}/model_training_data_dict.csv", index=False)

# ── 11. Summary ────────────────────────────────────────────────────────────────
pos = out[out["label_tender_appeared"] == 1]
neg = out[out["label_tender_appeared"] == 0]

print(f"\n{'='*55}")
print(f"model_training_data.csv")
print(f"{'='*55}")
print(f"  Rows:          {len(out):,}")
print(f"  Columns:       {len(out.columns)} ({len(A_COLS)} A-signals, {len(B_COLS)} B-signals, {len(TEMPORAL_KEEP)} temporal, {n_pc} PCs)")
print(f"  Positives:     {len(pos):,} ({len(pos[pos.horizon_days==90])} @90d, {len(pos[pos.horizon_days==180])} @180d, {len(pos[pos.horizon_days==365])} @365d)")
print(f"  Negatives:     {len(neg):,}  (same horizon distribution)")
print(f"  Class ratio:   {len(pos)/len(neg):.0f}:1  → set scale_pos_weight={len(pos)//len(neg)} in XGBoost")
print(f"  eval_date pos: {pos['eval_date'].min()} → {pos['eval_date'].max()}")
print(f"  eval_date neg: {neg['eval_date'].min()} → {neg['eval_date'].max()}")
print(f"\nLeakage check — AUC of eval_date alone:")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
df2 = out.dropna(subset=["eval_date"]).copy()
df2["eval_ts"] = pd.to_datetime(df2["eval_date"]).astype("int64") / 1e18
lr = LogisticRegression(max_iter=200).fit(df2[["eval_ts"]], df2["label_tender_appeared"])
auc = roc_auc_score(df2["label_tender_appeared"], lr.predict_proba(df2[["eval_ts"]])[:, 1])
auc = max(auc, 1 - auc)  # symmetric: 0.5 = no info
print(f"  AUC = {auc:.3f}  (0.5 = no leakage ✓,  >0.9 = leaked)")
print(f"\nData dictionary saved: model_training_data_dict.csv")
print("Done.")
