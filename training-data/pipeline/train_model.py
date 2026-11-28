#!/usr/bin/env python3
"""
train_model.py
Trains the Predikt binary classifier and evaluates it on a held-out time split.

Flow:
  1. Load model_training_data.csv
  2. Merge structural B-signals from first_iteration panel (country × year)
  3. Temporal split: train < 2026-03-01, test >= 2026-03-01
  4. Train XGBoost with GroupKFold CV (buyer_key)
  5. Evaluate on test set
  6. Save model + feature importance + predictions
"""

import json
import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    brier_score_loss, confusion_matrix,
)
from sklearn.calibration import calibration_curve

ROOT   = Path("/mnt/c/Users/hanne/prompt-strategy")
TRAIN  = ROOT / "training-data/output/model_training_data.csv"
PANEL  = ROOT / "first_iteration/data/panel_model_ready.parquet"
OUT    = ROOT / "training-data/output"

TEST_CUTOFF = "2026-03-01"

# ── 1. Load base training data ────────────────────────────────────────────────
print("Loading model_training_data.csv...")
df = pd.read_csv(TRAIN)
df["eval_date"] = pd.to_datetime(df["eval_date"])
df["eval_year"] = df["eval_date"].dt.year
print(f"  {len(df):,} rows | pos={(df.label_tender_appeared==1).sum()} neg={(df.label_tender_appeared==0).sum()}")

# ── 2. Merge structural B-signals from first_iteration panel ──────────────────
print("Merging first_iteration structural signals...")

panel = duckdb.query(f"SELECT * FROM read_parquet('{PANEL}')").df()

# Map EL → GR to match our country codes
panel["country"] = panel["country"].replace("EL", "GR")

# Select the most useful structural signals with good coverage (>85% non-null)
STRUCT_COLS = [
    "country", "year",
    "B_units_mri_per_100k",
    "B_units_ct_scan_per_100k",
    "B_units_rad_per_100k",
    "B_gov_capex_hospital_pc_gdp",
    "B_gov_capex_medprod_pc_gdp",
    "B_gov_spend_health_pc_gdp",
    "B_cohesion_selected_health_equipment_eur_per_cap",
    "B_cohesion_planned_health_2127_eur_per_cap",
    "B_beds_per_100k",
    "B_exams_ct_scan_per_100k",
    "B_exams_mri_per_100k",
    "B_health_exp_tot_hf_eur_hab",
    "B_pop_share_65plus",
    "B_gdp_pps_per_hab",
    "B_inflation_hicp",
]
avail = [c for c in STRUCT_COLS if c in panel.columns]
struct = panel[avail].drop_duplicates(subset=["country", "year"])

# For each row in df, join on country + eval_year
# If no exact year match, use most recent available year for that country
df = df.merge(struct, left_on=["country", "eval_year"], right_on=["country", "year"], how="left")
df = df.drop(columns=["year"], errors="ignore")

new_cols = [c for c in avail if c not in ("country", "year")]
coverage = {c: df[c].notna().mean() for c in new_cols}
print(f"  Merged {len(new_cols)} structural signals")
for c, cov in sorted(coverage.items(), key=lambda x: -x[1]):
    print(f"    {c:55} {cov*100:.0f}% coverage")

# ── 3. Define feature columns ─────────────────────────────────────────────────
A_COLS = [
    "A_pin", "A_expiry", "A_cycle", "A_mdr", "A_equip_age",
    "A_contract_end_365", "A_contract_end_180",
]
B_COLS = [
    "B_single_bid", "B_rrf_pressure", "B_health_growth",
    "B_fiscal_spike", "B_maintenance", "B_election_freeze", "B_recent_award",
    "B_hhi", "B_mod_count_12m",
    "B_region_cascade_90", "B_region_cascade_180", "B_region_cascade_365",
]
TEMPORAL = [
    "eval_month", "mdr_deadline_within_365d", "mdr_past_deadline",
    "rrf_days_to_deadline", "amp_q_pressure",
]
PC_COLS = [f"PC{i}" for i in range(1, 13)]
STRUCT_FEAT = [c for c in new_cols if df[c].notna().mean() > 0.5]  # keep >50% coverage

FEATURE_COLS = A_COLS + B_COLS + TEMPORAL + PC_COLS + STRUCT_FEAT

print(f"\nFeature matrix: {len(FEATURE_COLS)} features")
print(f"  A-signals:   {len(A_COLS)}")
print(f"  B-signals:   {len(B_COLS)}")
print(f"  Temporal:    {len(TEMPORAL)}")
print(f"  PCA comps:   {len(PC_COLS)}")
print(f"  Structural:  {len(STRUCT_FEAT)}")

# ── 4. Temporal split ─────────────────────────────────────────────────────────
print(f"\nSplitting on {TEST_CUTOFF}...")
df = df.dropna(subset=["buyer_key"])

train_df = df[df["eval_date"] < TEST_CUTOFF].copy()
test_df  = df[df["eval_date"] >= TEST_CUTOFF].copy()

print(f"  Train: {len(train_df):,} rows | pos={(train_df.label_tender_appeared==1).sum()} neg={(train_df.label_tender_appeared==0).sum()}")
print(f"  Test:  {len(test_df):,} rows  | pos={(test_df.label_tender_appeared==1).sum()} neg={(test_df.label_tender_appeared==0).sum()}")

X_train = train_df[FEATURE_COLS].fillna(0).values
y_train = train_df["label_tender_appeared"].values
groups  = train_df["buyer_key"].values

X_test  = test_df[FEATURE_COLS].fillna(0).values
y_test  = test_df["label_tender_appeared"].values

# ── 5. Class imbalance ────────────────────────────────────────────────────────
pos_count = y_train.sum()
neg_count = (y_train == 0).sum()
spw = round(pos_count / neg_count)
print(f"\nClass ratio train: {pos_count}:{neg_count} → scale_pos_weight={spw}")

# ── 6. Cross-validation on training set ───────────────────────────────────────
print("\nRunning 5-fold GroupKFold CV (grouped by buyer_key)...")
cv_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    eval_metric="auc",
    random_state=42,
    verbosity=0,
    use_label_encoder=False,
)
gkf = GroupKFold(n_splits=5)
cv_aucs = []
for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, groups)):
    cv_model.fit(X_train[tr_idx], y_train[tr_idx], verbose=False)
    prob = cv_model.predict_proba(X_train[va_idx])[:, 1]
    auc = roc_auc_score(y_train[va_idx], prob)
    cv_aucs.append(auc)
    print(f"  Fold {fold+1}: AUC = {auc:.4f}")
print(f"  Mean CV AUC = {np.mean(cv_aucs):.4f} ± {np.std(cv_aucs):.4f}")

# ── 7. Train final model on all training data ─────────────────────────────────
print("\nTraining final model...")
model = xgb.XGBClassifier(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.04,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    scale_pos_weight=spw,
    eval_metric="auc",
    random_state=42,
    verbosity=0,
    use_label_encoder=False,
)
model.fit(X_train, y_train, verbose=False)

# ── 8. Evaluate on test set ───────────────────────────────────────────────────
print("\n" + "="*55)
print("TEST SET EVALUATION")
print("="*55)

prob_test  = model.predict_proba(X_test)[:, 1]
pred_test  = (prob_test >= 0.5).astype(int)

auc  = roc_auc_score(y_test, prob_test)
ap   = average_precision_score(y_test, prob_test)
brier = brier_score_loss(y_test, prob_test)
prec = precision_score(y_test, pred_test, zero_division=0)
rec  = recall_score(y_test, pred_test, zero_division=0)
f1   = f1_score(y_test, pred_test, zero_division=0)
cm   = confusion_matrix(y_test, pred_test)

print(f"  AUC-ROC:          {auc:.4f}")
print(f"  Avg Precision:    {ap:.4f}")
print(f"  Brier score:      {brier:.4f}  (lower = better calibrated)")
print(f"  Precision@0.5:    {prec:.4f}")
print(f"  Recall@0.5:       {rec:.4f}")
print(f"  F1@0.5:           {f1:.4f}")
print(f"\n  Confusion matrix (rows=actual, cols=predicted):")
print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
print(f"    FN={cm[1,0]}  TP={cm[1,1]}")

# Precision at top-k
for k_pct in [0.1, 0.2, 0.3]:
    k = max(1, int(len(y_test) * k_pct))
    top_k_idx = np.argsort(prob_test)[-k:]
    prec_k = y_test[top_k_idx].mean()
    print(f"  Precision@top{int(k_pct*100)}%:   {prec_k:.4f}  ({k} contracts)")

# Star rating distribution
thresholds = [0.0, 0.40, 0.55, 0.70, 0.85, 1.01]
stars = pd.cut(prob_test, bins=thresholds, labels=[1, 2, 3, 4, 5], right=False)
print(f"\n  Predicted star distribution (test set):")
for s in [5, 4, 3, 2, 1]:
    n = (stars == s).sum()
    actual_pos = y_test[stars == s].mean() if n > 0 else 0
    print(f"    {s}★: {n:4d} contracts  |  {actual_pos*100:.0f}% are real positives")

# ── 9. Feature importance ─────────────────────────────────────────────────────
print("\n" + "="*55)
print("TOP 20 FEATURES BY IMPORTANCE")
print("="*55)
imp = pd.DataFrame({
    "feature": FEATURE_COLS,
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)
print(imp.head(20).to_string(index=False))

# ── 10. Save outputs ──────────────────────────────────────────────────────────
print("\nSaving outputs...")
OUT.mkdir(exist_ok=True)

# Model
model.save_model(str(OUT / "model.json"))

# Feature importance
imp.to_csv(OUT / "feature_importance.csv", index=False)

# Test predictions
test_preds = test_df[["buyer_key", "buyer_name", "country", "cpv_prefix",
                       "eval_date", "horizon_days", "label_tender_appeared"]].copy()
test_preds["prob"] = prob_test
test_preds["stars"] = pd.cut(prob_test, bins=thresholds, labels=[1,2,3,4,5], right=False).astype(float)
test_preds = test_preds.sort_values("prob", ascending=False)
test_preds.to_csv(OUT / "test_predictions.csv", index=False)

# Summary JSON
summary = {
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "train_cutoff": TEST_CUTOFF,
    "n_features": len(FEATURE_COLS),
    "n_features_structural": len(STRUCT_FEAT),
    "cv_auc_mean": float(np.mean(cv_aucs)),
    "cv_auc_std": float(np.std(cv_aucs)),
    "test_auc": float(auc),
    "test_avg_precision": float(ap),
    "test_brier": float(brier),
    "test_f1": float(f1),
    "scale_pos_weight": int(spw),
    "top10_features": imp.head(10)["feature"].tolist(),
}
with open(OUT / "model_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nOutputs saved to {OUT}/")
print("  model.json")
print("  feature_importance.csv")
print("  test_predictions.csv")
print("  model_summary.json")
print("\nDone.")
