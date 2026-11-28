#!/usr/bin/env python3
"""
Enriched Signal Dataset Builder + PCA Denoiser
Merges internal signal_features.csv with external sources,
runs PCA to remove correlated noise, outputs clean A/B signal dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import json, os

TODAY = pd.Timestamp("2026-11-28")
BASE = "/mnt/c/Users/hanne/prompt-strategy"

# ── 1. Load base dataset ──────────────────────────────────────────────────────
print("Loading base signal_features.csv...")
df = pd.read_csv(f"{BASE}/signal_features.csv")
print(f"  {len(df)} rows, {df['country'].nunique()} countries")

# ── 2. Load external files ────────────────────────────────────────────────────
print("Loading external data...")

eurostat  = pd.read_csv(f"{BASE}/external_eurostat.csv")   # country, yoy_change_1yr, trend
fiscal    = pd.read_csv(f"{BASE}/external_fiscal.csv")     # country, q_spike_multiplier, q_spike
rrf       = pd.read_csv(f"{BASE}/external_rrf.csv")        # country, pressure_score, rrf_health_eur_bn
elections = pd.read_csv(f"{BASE}/external_elections.csv")  # country, election_dampener, govt_change_recent

# Equipment age: load summary (country+CPV level), aggregate to country level
equip_path = f"{BASE}/external_equipment_age_summary.csv"
if os.path.exists(equip_path):
    eq_raw = pd.read_csv(equip_path)
    # Weight by total_awards to get country-level percentage
    eq_raw["_w_pct"] = eq_raw["pct_equipment_over_10yr"] * eq_raw["total_awards_2015_2018"]
    equip = (eq_raw.groupby("buyer_country")
             .apply(lambda g: pd.Series({
                 "pct_imaging_over_10yr": g["_w_pct"].sum() / g["total_awards_2015_2018"].sum()
             }))
             .reset_index()
             .rename(columns={"buyer_country": "country"}))
    print(f"  Equipment age: loaded from TED API summary ({len(equip)} countries)")
else:
    # COCIR 2021 fallback — country-level % of imaging over 10yr old
    equip = pd.DataFrame([
        {"country":"IT","pct_imaging_over_10yr":28},{"country":"GR","pct_imaging_over_10yr":35},
        {"country":"ES","pct_imaging_over_10yr":24},{"country":"PL","pct_imaging_over_10yr":31},
        {"country":"RO","pct_imaging_over_10yr":42},{"country":"HR","pct_imaging_over_10yr":33},
        {"country":"BG","pct_imaging_over_10yr":45},{"country":"LT","pct_imaging_over_10yr":36},
        {"country":"HU","pct_imaging_over_10yr":29},{"country":"CZ","pct_imaging_over_10yr":22},
        {"country":"SK","pct_imaging_over_10yr":25},{"country":"SE","pct_imaging_over_10yr":12},
        {"country":"FI","pct_imaging_over_10yr":10},{"country":"NO","pct_imaging_over_10yr":11},
        {"country":"DK","pct_imaging_over_10yr":13},{"country":"DE","pct_imaging_over_10yr":14},
        {"country":"NL","pct_imaging_over_10yr":11},{"country":"FR","pct_imaging_over_10yr":18},
        {"country":"BE","pct_imaging_over_10yr":15},{"country":"AT","pct_imaging_over_10yr":16},
        {"country":"LV","pct_imaging_over_10yr":34},{"country":"EE","pct_imaging_over_10yr":30},
        {"country":"PT","pct_imaging_over_10yr":20},{"country":"SI","pct_imaging_over_10yr":22},
    ])
    print("  Equipment age: COCIR 2021 fallback")

# Fix Greece code: Eurostat uses EL, rest use GR
eurostat["country"] = eurostat["country"].replace("EL","GR")

# ── 3. Join external signals onto base ────────────────────────────────────────
print("Merging external signals...")

df = df.merge(
    eurostat[["country","yoy_change_1yr","yoy_change_3yr","trend"]],
    on="country", how="left"
)
df = df.merge(
    fiscal[["country","q_spike_multiplier","q_spike"]],
    on="country", how="left"
)
df = df.merge(
    rrf[["country","pressure_score","rrf_health_eur_bn"]].rename(
        columns={"pressure_score":"rrf_pressure_score"}),
    on="country", how="left"
)
df = df.merge(
    elections[["country","election_dampener","govt_change_recent"]],
    on="country", how="left"
)
df = df.merge(
    equip[["country","pct_imaging_over_10yr"]],
    on="country", how="left"
)

print(f"  Merged dataset: {len(df)} rows, {len(df.columns)} columns")

# ── 4. Engineer signal features (transform to [0,1], higher = stronger signal) ──

def safe_signal(days, max_days):
    """Convert days-until to 0-1 signal. Closer = higher. Null/negative = 0."""
    if pd.isna(days):
        return 0.0
    if days <= 0:
        return 0.0
    return float(np.clip(1.0 - days / max_days, 0, 1))

# ── A-signals (primary predictors) ──
df["A_pin"]     = df["signal_pin_days"].apply(lambda x: 1.0 if (pd.notna(x) and x < 180) else 0.0)
df["A_expiry"]  = df["signal_expiry_days"].apply(lambda x: safe_signal(x, 730))
df["A_cycle"]   = df["signal_cycle_days"].apply(lambda x: safe_signal(x, 540))
df["A_mdr"]     = df["signal_mdr_days"].apply(lambda x: safe_signal(x, 730) if (pd.notna(x) and x > 0) else 0.0)

# Equipment age A-signal: imaging CPVs only
imaging_cpvs = {"33110","33111","33112","33113","33115"}
df["A_equip_age"] = np.where(
    df["cpv_prefix"].isin(imaging_cpvs),
    df["pct_imaging_over_10yr"].fillna(20) / 100.0,
    0.0
)

# ── B-signals (amplifiers, positive) ──
df["B_single_bid"]     = df["amp_single_bid"].fillna(0).astype(float)
df["B_rrf_pressure"]   = df["rrf_pressure_score"].fillna(0) / 3.0        # normalise 0-3 → 0-1
df["B_health_growth"]  = df["yoy_change_1yr"].fillna(0).clip(-2, 2) / 2  # normalise
df["B_fiscal_spike"]   = (df["q_spike_multiplier"].fillna(1.0) - 1.0).clip(0, 1)
df["B_maintenance"]    = df["amp_maintenance_buyer"].fillna(0).astype(float)

# ── B-signals (dampeners, negative direction — flip so higher = stronger dampener) ──
df["B_election_freeze"]  = df["election_dampener"].fillna(0) / 3.0
df["B_mod_count"]        = df["amp_mod_count"].fillna(0).clip(0, 5) / 5.0
df["B_recent_award"]     = df["amp_days_since_award"].apply(
    lambda x: float(np.clip(1 - x/365, 0, 1)) if pd.notna(x) else 0.0
)
df["B_govt_change"]      = df["govt_change_recent"].fillna(0).astype(float)

# ── 5. PCA on combined signal space ──────────────────────────────────────────
print("\nRunning PCA...")

A_cols = ["A_pin","A_expiry","A_cycle","A_mdr","A_equip_age"]
B_amp_cols  = ["B_single_bid","B_rrf_pressure","B_health_growth","B_fiscal_spike","B_maintenance"]
B_damp_cols = ["B_election_freeze","B_mod_count","B_recent_award","B_govt_change"]
all_signal_cols = A_cols + B_amp_cols + B_damp_cols

X = df[all_signal_cols].fillna(0).values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=len(all_signal_cols))
pca.fit(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)
n_components = int(np.argmax(cumulative >= 0.80)) + 1

print(f"\nVariance explained by component:")
for i, (e, c) in enumerate(zip(explained, cumulative)):
    marker = " ← keep" if i < n_components else ""
    print(f"  PC{i+1}: {e*100:.1f}%  (cumulative: {c*100:.1f}%){marker}")

print(f"\nComponents needed for 80% variance: {n_components}")

# Loadings — which signals drive each component
loadings = pd.DataFrame(
    pca.components_[:n_components].T,
    index=all_signal_cols,
    columns=[f"PC{i+1}" for i in range(n_components)]
)

print("\nTop signal loadings per component (|loading| > 0.25):")
for col in loadings.columns:
    strong = loadings[col][loadings[col].abs() > 0.25].sort_values(key=abs, ascending=False)
    if len(strong):
        print(f"\n  {col}:")
        for sig, val in strong.items():
            direction = "↑ amplifier" if val > 0 else "↓ dampener"
            print(f"    {sig:30}: {val:+.3f}  {direction}")

# Save loadings
loadings.to_csv(f"{BASE}/pca_loadings.csv")
print(f"\nLoadings saved to pca_loadings.csv")

# ── 6. Add PC scores to dataset ───────────────────────────────────────────────
pca_keep = PCA(n_components=n_components)
X_pca = pca_keep.fit_transform(X_scaled)

for i in range(n_components):
    df[f"PC{i+1}"] = X_pca[:, i]

# ── 7. Final A/B labelled dataset ─────────────────────────────────────────────
# Signal classification summary
signal_map = {
    "A_pin":            {"type":"A","name":"Prior Information Notice",    "direction":"amplifier"},
    "A_expiry":         {"type":"A","name":"Contract Expiry",             "direction":"amplifier"},
    "A_cycle":          {"type":"A","name":"Buyer Procurement Cycle",     "direction":"amplifier"},
    "A_mdr":            {"type":"A","name":"MDR Compliance Deadline",     "direction":"amplifier"},
    "A_equip_age":      {"type":"A","name":"Equipment Age (imaging >10yr)","direction":"amplifier"},
    "B_single_bid":     {"type":"B","name":"Single-bid Incumbent",        "direction":"amplifier"},
    "B_rrf_pressure":   {"type":"B","name":"RRF Spending Pressure",       "direction":"amplifier"},
    "B_health_growth":  {"type":"B","name":"Eurostat Health Spend Growth","direction":"amplifier"},
    "B_fiscal_spike":   {"type":"B","name":"Fiscal Q4/Q2 Pressure",       "direction":"amplifier"},
    "B_maintenance":    {"type":"B","name":"Maintenance Surge",           "direction":"amplifier"},
    "B_election_freeze":{"type":"B","name":"Election Freeze Risk",        "direction":"dampener"},
    "B_mod_count":      {"type":"B","name":"Modification Count",          "direction":"dampener"},
    "B_recent_award":   {"type":"B","name":"Recently Awarded Contract",   "direction":"dampener"},
    "B_govt_change":    {"type":"B","name":"Government Change",           "direction":"dampener"},
}

with open(f"{BASE}/signal_map.json","w") as f:
    json.dump(signal_map, f, indent=2)

# Save enriched dataset
out_cols = (
    ["buyer_key","buyer_name","country","cpv_prefix","eval_date","horizon_days"] +
    all_signal_cols +
    [f"PC{i+1}" for i in range(n_components)] +
    ["label_tender_appeared","label_tender_date"]
)
out_cols = [c for c in out_cols if c in df.columns]
df[out_cols].to_csv(f"{BASE}/enriched_signal_features.csv", index=False)

print(f"\nEnriched dataset: {len(df)} rows → enriched_signal_features.csv")
print(f"Columns: {len(out_cols)} ({len(A_cols)} A-signals, {len(B_amp_cols+B_damp_cols)} B-signals, {n_components} PCs)")

# ── 8. Quick correlation check (remove redundant B-signals) ───────────────────
print("\nSignal correlation matrix (B-signals vs A-signals):")
corr = df[A_cols + B_amp_cols + B_damp_cols].corr()
# Flag pairs with |corr| > 0.6 (potential duplicates)
print("Highly correlated pairs (|r| > 0.6):")
found = False
for i, c1 in enumerate(all_signal_cols):
    for c2 in all_signal_cols[i+1:]:
        r = corr.loc[c1, c2]
        if abs(r) > 0.6:
            print(f"  {c1} ↔ {c2}: r={r:.3f} ← consider merging")
            found = True
if not found:
    print("  None — all signals sufficiently independent")

print("\nDone.")
