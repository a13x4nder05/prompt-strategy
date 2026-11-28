#!/usr/bin/env python3
"""
Signal Features V3 — Data-driven A/B signal discovery
Merges all mined feature files, runs PCA to cut noise,
outputs the final training dataset for the probability model.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import json

BASE = "/mnt/c/Users/hanne/prompt-strategy"
JOIN_KEY = ["buyer_key", "country", "cpv_prefix", "eval_date", "horizon_days"]

# ── 1. Load all three mined feature files ─────────────────────────────────────
print("Loading mined feature files...")

buyer  = pd.read_csv(f"{BASE}/features_buyer_behavior.csv")
market = pd.read_csv(f"{BASE}/features_market_regional.csv")
temp   = pd.read_csv(f"{BASE}/features_temporal_structural.csv")

print(f"  buyer:  {len(buyer):,} rows, {len(buyer.columns)} cols")
print(f"  market: {len(market):,} rows, {len(market.columns)} cols")
print(f"  temp:   {len(temp):,} rows, {len(temp.columns)} cols")

# Normalize eval_date to string for joining
for df in [buyer, market, temp]:
    df["eval_date"] = df["eval_date"].astype(str)

# ── 2. Merge on join key ───────────────────────────────────────────────────────
print("\nMerging on buyer_key+country+cpv_prefix+eval_date+horizon_days...")

# Start with buyer (most rows), left join market and temp
# buyer_key can be null — use buyer_name+country+cpv_prefix+horizon as fallback
def make_key(df):
    return (df["buyer_name"].fillna("").astype(str) + "|" +
            df["country"].fillna("").astype(str) + "|" +
            df["cpv_prefix"].fillna("").astype(str) + "|" +
            df["eval_date"].astype(str) + "|" +
            df["horizon_days"].astype(str))

buyer["_mk"]  = make_key(buyer)
market["_mk"] = make_key(market)
temp["_mk"]   = make_key(temp)

# Drop duplicate columns before merge
market_cols = [c for c in market.columns if c not in buyer.columns or c in ["_mk"]]
temp_cols   = [c for c in temp.columns   if c not in buyer.columns or c in ["_mk"]]

df = buyer.merge(
    market[market_cols],
    on="_mk", how="left"
).merge(
    temp[temp_cols],
    on="_mk", how="left"
).drop(columns=["_mk"])

print(f"  Merged: {len(df):,} rows, {len(df.columns)} columns")
print(f"  Label distribution: {df['label_tender_appeared'].value_counts().to_dict()}")

# ── 3. Clean data issues ───────────────────────────────────────────────────────
print("\nCleaning data issues...")

# Cap inf values in growth columns
for col in ["country_cpv_yoy_growth", "eu_cpv_yoy_growth"]:
    if col in df.columns:
        n_inf = np.isinf(df[col]).sum()
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).clip(-5, 5)
        print(f"  {col}: capped {n_inf} inf values")

# Log-transform value columns (skewed by large framework contracts)
for col in ["country_cpv_avg_value_1yr", "country_cpv_max_value_1yr", "last_award_value"]:
    if col in df.columns:
        df[col] = np.log1p(df[col].clip(lower=0))

# ── 4. Select features for PCA ────────────────────────────────────────────────
print("\nSelecting features (>15% non-null coverage)...")

# All candidate feature columns (exclude id/label cols)
exclude = {
    "buyer_key","buyer_name","country","cpv_prefix","nuts2",
    "eval_date","horizon_days","label_tender_appeared","label_tender_date",
    "source_tender_id","signal_expiry_currency"
}
candidate_cols = [c for c in df.columns if c not in exclude]

# Check coverage
coverage = {}
for col in candidate_cols:
    try:
        pct = df[col].notna().mean()
        coverage[col] = pct
    except Exception:
        pass

# Keep columns with >15% non-null
feature_cols = [c for c, pct in coverage.items() if pct >= 0.15]
sparse_cols  = [c for c, pct in coverage.items() if pct < 0.15]

print(f"  Kept: {len(feature_cols)} features (≥15% coverage)")
print(f"  Dropped as too sparse: {len(sparse_cols)}")
if sparse_cols:
    for c in sorted(sparse_cols):
        print(f"    {c}: {coverage[c]*100:.1f}%")

# ── 5. Build feature matrix ───────────────────────────────────────────────────
print(f"\nBuilding feature matrix ({len(df):,} × {len(feature_cols)})...")

X_df = df[feature_cols].copy()

# Impute: 0 for counts/binary, median for continuous
for col in X_df.columns:
    if X_df[col].isna().any():
        # Binary/count cols → 0
        if X_df[col].dropna().isin([0, 1]).all() or col.startswith(("has_","is_","rrf_","mdr_","cpv_")):
            X_df[col] = X_df[col].fillna(0)
        else:
            X_df[col] = X_df[col].fillna(X_df[col].median())

X = X_df.values.astype(float)

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 6. PCA ────────────────────────────────────────────────────────────────────
print("\nRunning PCA...")

pca_full = PCA(n_components=min(len(feature_cols), len(df)))
pca_full.fit(X_scaled)

explained   = pca_full.explained_variance_ratio_
cumulative  = np.cumsum(explained)
n_keep      = int(np.argmax(cumulative >= 0.80)) + 1

print(f"\nVariance explained:")
for i, (e, c) in enumerate(zip(explained[:15], cumulative[:15])):
    marker = " ◀ keep" if i < n_keep else ""
    print(f"  PC{i+1:2d}: {e*100:5.1f}%  cumulative: {c*100:5.1f}%{marker}")
print(f"\n  → {n_keep} components for 80% variance (of {len(feature_cols)} features)")

# ── 7. Signal importance — which raw features drive each component ─────────────
print("\nTop feature loadings per PC (|loading| > 0.30):")

loadings = pd.DataFrame(
    pca_full.components_[:n_keep].T,
    index=feature_cols,
    columns=[f"PC{i+1}" for i in range(n_keep)]
)

signal_map = {}
for pc in loadings.columns:
    strong = loadings[pc][loadings[pc].abs() > 0.30].sort_values(key=abs, ascending=False)
    if len(strong):
        print(f"\n  {pc}:")
        for feat, val in strong.head(5).items():
            direction = "↑" if val > 0 else "↓"
            print(f"    {direction} {feat:45}: {val:+.3f}")
            signal_map.setdefault(feat, {"max_loading": 0, "pc": "", "direction": ""})
            if abs(val) > abs(signal_map[feat]["max_loading"]):
                signal_map[feat] = {
                    "max_loading": round(val, 3),
                    "primary_pc": pc,
                    "direction": "amplifier" if val > 0 else "dampener"
                }

# ── 8. Classify signals as A (primary predictor) or B (modifier) ─────────────
print("\n\nSignal classification:")

# A-signals: high individual predictive power, directly tied to a contract event
A_SIGNAL_PATTERNS = {
    "days_to_contract_end", "contract_end_in_365d", "contract_end_in_180d",
    "signal_expiry_days", "signal_pin_days", "has_active_pin", "days_since_pin",
    "mdr_days_remaining", "mdr_deadline_within_365d", "mdr_deadline_within_180d",
    "buyer_avg_interval_days", "signal_cycle_days", "days_since_last_tender",
    "buyer_medtech_count_all", "has_prior_award",
    "equip_age_signal", "pct_imaging_over_10yr",
    "region_same_cpv_count_90d", "region_same_cpv_count_180d",
}

classified = {}
for feat in feature_cols:
    if feat in A_SIGNAL_PATTERNS or any(feat.startswith(p) for p in
        ["days_to_","contract_end_","mdr_","signal_","equip_","region_same_"]):
        classified[feat] = "A"
    else:
        classified[feat] = "B"

a_count = sum(1 for v in classified.values() if v == "A")
b_count = sum(1 for v in classified.values() if v == "B")
print(f"  A-signals (primary): {a_count}")
print(f"  B-signals (modifiers): {b_count}")

# ── 9. Add PC scores + save final dataset ────────────────────────────────────
pca_keep = PCA(n_components=n_keep)
X_pca = pca_keep.fit_transform(X_scaled)

result = df[
    ["buyer_key","buyer_name","country","cpv_prefix","nuts2","eval_date","horizon_days"] +
    feature_cols +
    ["label_tender_appeared","label_tender_date"]
].copy()

for i in range(n_keep):
    result[f"PC{i+1}"] = X_pca[:, i]

out_path = f"{BASE}/signal_features_v3.csv"
result.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
print(f"  {len(result):,} rows × {len(result.columns)} columns")
print(f"  ({a_count} A-signals, {b_count} B-signals, {n_keep} PCs)")

# ── 10. Save metadata ─────────────────────────────────────────────────────────
meta = {
    "total_rows": len(result),
    "positive_examples": int((result["label_tender_appeared"] == 1).sum()),
    "negative_examples": int((result["label_tender_appeared"] == 0).sum()),
    "n_features": len(feature_cols),
    "n_pcs": n_keep,
    "variance_explained_80pct": float(cumulative[n_keep-1]),
    "features_dropped_sparse": sparse_cols,
    "feature_coverage": {c: round(coverage[c], 3) for c in feature_cols},
    "signal_classification": classified,
    "pca_loadings": {
        feat: info for feat, info in signal_map.items()
    }
}

with open(f"{BASE}/signal_features_v3_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("Metadata saved: signal_features_v3_meta.json")

# ── 11. Correlation check: flag redundant features ────────────────────────────
print("\nHighly correlated feature pairs (|r| > 0.75):")
corr = X_df.corr()
found = False
for i, c1 in enumerate(feature_cols):
    for c2 in feature_cols[i+1:]:
        r = corr.loc[c1, c2]
        if abs(r) > 0.75:
            print(f"  {c1} ↔ {c2}: r={r:.3f}")
            found = True
if not found:
    print("  None above 0.75")

print("\nDone.")
