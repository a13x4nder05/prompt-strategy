#!/usr/bin/env python3
"""
train_survival_model.py
XGBoost-AFT survival model: predicts days until next tender per buyer+CPV.

Data structure:
  One row per buyer+CPV pair (not per eval_date).
  time_days  = days from last award to next competition notice (observed)
             = days from last award to TODAY (censored — no competition yet)
  event      = 1 if competition observed, 0 if censored

Regional B-signals from first_iteration panel joined by country+year.
Pre-2021 rows use nearest available year (structural signals change slowly).

Output:
  P(tender within 90d), P(tender within 180d), P(tender within 365d) per buyer
"""

import json
import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from datetime import date
from collections import defaultdict
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

ROOT   = Path("/mnt/c/Users/hanne/prompt-strategy")
PARQUET = ROOT / "win-before-the-tender-drops/data/notices.parquet"
PANEL   = ROOT / "first_iteration/data/panel_model_ready.parquet"
OUT     = ROOT / "training-data/output"
TODAY   = date(2026, 11, 28)

MEDTECH_PREFIXES = {
    '33100','33110','33111','33112','33113','33115',
    '33140','33141','33150','33160','33170','33180','33190',
}

MDR_DEADLINES = {
    '33150': date(2026, 5, 26),
    '33110': date(2027,12,31), '33111': date(2027,12,31),
    '33112': date(2027,12,31), '33113': date(2027,12,31),
    '33115': date(2027,12,31), '33170': date(2027,12,31),
    '33140': date(2027,12,31), '33141': date(2027,12,31),
    '33100': date(2027,12,31), '33160': date(2028, 5,26),
    '33190': date(2028, 5,26), '33180': date(2028, 5,26),
}
RRF_HIGH     = {'PL','RO','IT','ES','GR','HR','PT'}
RRF_DEADLINE = date(2026,12,31)
IMAGING_CPV  = {'33110','33111','33112','33113','33115'}

# ── helpers ───────────────────────────────────────────────────────────────────
def _iter_cpv(v):
    if v is None: return []
    try: return list(v)
    except TypeError: return [v]

def extract_cpv_prefix(cpv_codes):
    for c in _iter_cpv(cpv_codes):
        s = str(c).strip().split('-')[0][:5]
        if s in MEDTECH_PREFIXES: return s
    return None

def parse_json(val):
    if val is None: return []
    try: return list(val)
    except TypeError: pass
    try: return json.loads(val)
    except: return []

def to_date(val):
    if val is None: return None
    if isinstance(val, date): return val
    try: return pd.to_datetime(val).date()
    except: return None

# ── 1. Load notices ───────────────────────────────────────────────────────────
print("Loading notices.parquet...")
df = duckdb.query(f"SELECT * FROM read_parquet('{PARQUET}')").df()
df['pub_date']   = pd.to_datetime(df['published_at']).dt.date
df['cpv_prefix'] = df['cpv_codes'].apply(extract_cpv_prefix)
df['buyer_key']  = df['buyer_id'].fillna(df['buyer_name'])
df = df[df['cpv_prefix'].notna()].copy()
print(f"  {len(df):,} MedTech notices")

# ── 2. Build survival dataset ─────────────────────────────────────────────────
print("Building survival dataset...")

# Index: awards and competitions per buyer+CPV
awards_idx = defaultdict(list)   # (buyer_key, cpv) -> [(award_date, lots)]
comps_idx  = defaultdict(list)   # (buyer_key, cpv) -> [comp_date]
pins_idx   = defaultdict(list)   # (buyer_key, cpv) -> [pin_date]
mods_idx   = defaultdict(list)   # (buyer_key, cpv) -> [mod_date]
single_bid_set = set()

for _, row in df.iterrows():
    bk  = row['buyer_key']
    cpv = row['cpv_prefix']
    ntype = row['notice_type']
    pdate = row['pub_date']

    if ntype == 'award':
        awards_idx[(bk, cpv)].append(pdate)
        awards_data = parse_json(row.get('awards'))
        if any(a.get('tenders_received') == 1 for a in awards_data):
            single_bid_set.add((bk, cpv))
    elif ntype == 'competition':
        comps_idx[(bk, cpv)].append(pdate)
    elif ntype == 'prior_info':
        pins_idx[(bk, cpv)].append(pdate)
    elif ntype == 'modification':
        mods_idx[(bk, cpv)].append(pdate)

# Build regional competition index for cascade signals
regional_comps = defaultdict(list)
for _, row in df[df['notice_type']=='competition'].iterrows():
    regional_comps[(row['country'], row['cpv_prefix'])].append(row['pub_date'])
for k in regional_comps:
    regional_comps[k] = sorted(regional_comps[k])

import bisect
def count_before(dates, ref, window):
    if not dates: return 0
    lo = bisect.bisect_right(dates, ref.__class__(ref.year - 3, 1, 1))  # rough lower
    cutoff = (pd.Timestamp(ref) - pd.Timedelta(days=window)).date()
    lo = bisect.bisect_right(dates, cutoff)
    hi = bisect.bisect_right(dates, ref)
    return hi - lo

rows = []
for (bk, cpv), award_dates in awards_idx.items():
    award_dates = sorted(award_dates)
    ref_date    = award_dates[-1]   # most recent award = reference point

    # Find country for this buyer
    buyer_rows = df[(df['buyer_key'] == bk) & (df['cpv_prefix'] == cpv)]
    if buyer_rows.empty: continue
    country    = buyer_rows['country'].iloc[0]
    buyer_name = buyer_rows['buyer_name'].iloc[0] if 'buyer_name' in buyer_rows else bk

    # Time-to-event
    future_comps = sorted([d for d in comps_idx.get((bk, cpv), []) if d > ref_date])
    if future_comps:
        event      = 1
        time_days  = (future_comps[0] - ref_date).days
    else:
        event      = 0
        time_days  = (TODAY - ref_date).days

    if time_days <= 0: continue

    # ── Features at ref_date ──────────────────────────────────────────────────
    r = {
        'buyer_key':  bk,
        'buyer_name': buyer_name,
        'country':    country,
        'cpv_prefix': cpv,
        'ref_date':   ref_date,
        'time_days':  time_days,
        'event':      event,
    }

    # A-signals
    past_pins  = [d for d in pins_idx.get((bk, cpv), []) if d <= ref_date]
    r['A_pin'] = 1.0 if past_pins and (ref_date - max(past_pins)).days < 180 else 0.0

    past_comps = sorted([d for d in comps_idx.get((bk, cpv), []) if d <= ref_date])
    if len(past_comps) >= 2:
        intervals = [(past_comps[i+1]-past_comps[i]).days for i in range(len(past_comps)-1)]
        median_iv = int(np.median(intervals))
        last_comp = past_comps[-1]
        if isinstance(last_comp, date):
            pred_next = last_comp + pd.Timedelta(days=median_iv)
            pred_next = pred_next.date() if hasattr(pred_next, 'date') else pred_next
        else:
            pred_next = last_comp
        cycle_days = (pred_next - ref_date).days if isinstance(pred_next, date) else (pd.Timestamp(pred_next).date() - ref_date).days
        r['A_cycle']     = float(np.clip(1 - cycle_days/540, 0, 1)) if cycle_days > 0 else 0.0
        r['A_cycle_days'] = cycle_days
    else:
        r['A_cycle']      = 0.0
        r['A_cycle_days'] = None

    mdr = MDR_DEADLINES.get(cpv)
    mdr_days = (mdr - ref_date).days if mdr else None
    r['A_mdr'] = float(np.clip(1 - mdr_days/730, 0, 1)) if mdr_days and mdr_days > 0 else 0.0

    # Contract expiry: use previous competition lots (approximate)
    # Proxy: if buyer has averaged ~4yr cycles, next expiry = last_comp + 4yr
    if past_comps:
        last_c = past_comps[-1]
        approx_expiry = (pd.Timestamp(last_c) + pd.Timedelta(days=4*365)).date()
        exp_days = (approx_expiry - ref_date).days
        r['A_expiry']          = float(np.clip(1 - exp_days/730, 0, 1)) if exp_days > 0 else 0.0
        r['A_contract_end_365'] = 1 if 0 < exp_days <= 365 else 0
        r['A_contract_end_180'] = 1 if 0 < exp_days <= 180 else 0
    else:
        r['A_expiry']           = 0.0
        r['A_contract_end_365'] = 0
        r['A_contract_end_180'] = 0

    r['A_equip_age'] = 0.2 if cpv in IMAGING_CPV else 0.0  # will be overridden by merge

    # B-signals
    r['B_single_bid']   = 1 if (bk, cpv) in single_bid_set else 0
    r['B_rrf_pressure'] = 1 if country in RRF_HIGH else 0

    past_mods = sorted([d for d in mods_idx.get((bk, cpv), []) if d <= ref_date])
    mods_12m  = sum(1 for d in past_mods if (ref_date - d).days <= 365)
    r['B_mod_count_12m'] = min(mods_12m, 5) / 5.0

    r['B_hhi'] = 0.0  # placeholder — computed from awards in model_training_data already

    # Regional cascade
    r['B_region_cascade_90']  = count_before(regional_comps.get((country, cpv), []), ref_date, 90)
    r['B_region_cascade_180'] = count_before(regional_comps.get((country, cpv), []), ref_date, 180)
    r['B_region_cascade_365'] = count_before(regional_comps.get((country, cpv), []), ref_date, 365)

    # Temporal
    r['eval_month']             = ref_date.month
    r['mdr_deadline_within_365d'] = 1 if mdr_days and 0 < mdr_days <= 365 else 0
    r['mdr_past_deadline']        = 1 if mdr_days and mdr_days <= 0 else 0
    r['rrf_days_to_deadline']     = (RRF_DEADLINE - ref_date).days if country in RRF_HIGH else 0

    r['n_prior_awards'] = len(award_dates)
    r['n_prior_comps']  = len(past_comps)
    r['ref_year']       = ref_date.year

    rows.append(r)

surv = pd.DataFrame(rows)
print(f"  {len(surv):,} buyer+CPV pairs")
print(f"  Events (observed): {surv['event'].sum():,}  ({surv['event'].mean()*100:.0f}%)")
print(f"  Censored:          {(surv['event']==0).sum():,}  ({(surv['event']==0).mean()*100:.0f}%)")
print(f"  Median time (events): {surv[surv['event']==1]['time_days'].median():.0f} days")
print(f"  Median time (censored): {surv[surv['event']==0]['time_days'].median():.0f} days")

# ── 3. Merge first_iteration structural B-signals ─────────────────────────────
print("\nMerging structural B-signals from first_iteration panel...")
panel = duckdb.query(f"SELECT * FROM read_parquet('{PANEL}')").df()
panel['country'] = panel['country'].replace('EL', 'GR')

STRUCT_COLS = [
    'country', 'year',
    'B_units_mri_per_100k', 'B_units_ct_scan_per_100k', 'B_units_rad_per_100k',
    'B_gov_capex_hospital_pc_gdp', 'B_gov_capex_medprod_pc_gdp',
    'B_gov_spend_health_pc_gdp', 'B_health_exp_tot_hf_eur_hab',
    'B_cohesion_selected_health_equipment_eur_per_cap',
    'B_cohesion_planned_health_2127_eur_per_cap',
    'B_beds_per_100k', 'B_exams_ct_scan_per_100k', 'B_exams_mri_per_100k',
    'B_pop_share_65plus', 'B_gdp_pps_per_hab', 'B_inflation_hicp',
    'B_gov_capex_health_pc_gdp', 'B_wb_health_exp_per_cap_usd',
]
avail_struct = [c for c in STRUCT_COLS if c in panel.columns]
struct = panel[avail_struct].drop_duplicates(subset=['country','year'])

# For each country, fill missing years with nearest available using forward/back fill
all_years = list(range(2012, 2027))
all_countries = surv['country'].unique()
struct_full_rows = []
for ctry in all_countries:
    ctry_data = struct[struct['country'] == ctry].set_index('year')
    for yr in all_years:
        if yr in ctry_data.index:
            row = ctry_data.loc[yr].to_dict()
        else:
            # Use nearest available year
            avail_years = sorted(ctry_data.index.tolist())
            if not avail_years:
                row = {c: np.nan for c in avail_struct if c not in ('country','year')}
            else:
                nearest = min(avail_years, key=lambda y: abs(y - yr))
                row = ctry_data.loc[nearest].to_dict()
        row['country'] = ctry
        row['year'] = yr
        struct_full_rows.append(row)

struct_full = pd.DataFrame(struct_full_rows)
surv['ref_year'] = pd.to_datetime(surv['ref_date']).dt.year
surv = surv.merge(struct_full, left_on=['country','ref_year'], right_on=['country','year'], how='left')
surv = surv.drop(columns=['year'], errors='ignore')

struct_feat = [c for c in avail_struct if c not in ('country','year')]
print(f"  Added {len(struct_feat)} structural signals")
for c in struct_feat:
    cov = surv[c].notna().mean()
    print(f"    {c:50} {cov*100:.0f}% coverage")

# ── 4. Define features ────────────────────────────────────────────────────────
A_COLS = ['A_pin','A_expiry','A_cycle','A_mdr','A_equip_age',
          'A_contract_end_365','A_contract_end_180']
B_COLS = ['B_single_bid','B_rrf_pressure','B_mod_count_12m','B_hhi',
          'B_region_cascade_90','B_region_cascade_180','B_region_cascade_365']
TEMPORAL = ['eval_month','mdr_deadline_within_365d','mdr_past_deadline','rrf_days_to_deadline']
META     = ['n_prior_awards','n_prior_comps']
STRUCT   = [c for c in struct_feat if surv[c].notna().mean() > 0.3]

FEATURE_COLS = A_COLS + B_COLS + TEMPORAL + META + STRUCT
print(f"\nFeature matrix: {len(FEATURE_COLS)} features")
print(f"  A-signals: {len(A_COLS)}  B-signals: {len(B_COLS)}  Temporal: {len(TEMPORAL)}")
print(f"  Structural from first_iteration: {len(STRUCT)}")

# ── 5. Temporal split ─────────────────────────────────────────────────────────
surv['ref_date_dt'] = pd.to_datetime(surv['ref_date'])
TEST_CUTOFF = '2026-03-01'
train_df = surv[surv['ref_date_dt'] < TEST_CUTOFF].copy()
test_df  = surv[surv['ref_date_dt'] >= TEST_CUTOFF].copy()
print(f"\nTrain: {len(train_df):,} rows  (events={train_df['event'].sum()})")
print(f"Test:  {len(test_df):,} rows  (events={test_df['event'].sum()})")

X_train = train_df[FEATURE_COLS].fillna(0).values.astype(float)
X_test  = test_df[FEATURE_COLS].fillna(0).values.astype(float)

# AFT labels: y_lower = time, y_upper = time (event) or +inf (censored)
INF = 1e6
y_lower_train = train_df['time_days'].values.astype(float)
y_upper_train = np.where(train_df['event']==1, train_df['time_days'], INF).astype(float)
y_lower_test  = test_df['time_days'].values.astype(float)
y_upper_test  = np.where(test_df['event']==1, test_df['time_days'], INF).astype(float)

# ── 6. Train XGBoost-AFT ──────────────────────────────────────────────────────
print("\nTraining XGBoost-AFT survival model...")

dtrain = xgb.DMatrix(X_train)
dtrain.set_float_info('label_lower_bound', y_lower_train)
dtrain.set_float_info('label_upper_bound', y_upper_train)

dtest = xgb.DMatrix(X_test)
dtest.set_float_info('label_lower_bound', y_lower_test)
dtest.set_float_info('label_upper_bound', y_upper_test)

params = {
    'objective':                    'survival:aft',
    'aft_loss_distribution':        'normal',
    'aft_loss_distribution_scale':  1.0,
    'eval_metric':                  'aft-nloglik',
    'max_depth':                    4,
    'learning_rate':                0.04,
    'subsample':                    0.8,
    'colsample_bytree':             0.8,
    'min_child_weight':             3,
    'seed':                         42,
    'verbosity':                    0,
}

model = xgb.train(
    params, dtrain,
    num_boost_round=400,
    evals=[(dtrain,'train'),(dtest,'test')],
    verbose_eval=50,
)

# ── 7. Predict survival probabilities ─────────────────────────────────────────
# XGBoost-AFT with normal distribution:
# log(T) = mu + sigma * Z,  Z ~ N(0,1)
# mu = model.predict(X)  (log-time prediction)
# sigma = aft_loss_distribution_scale = 1.0
# P(T <= t) = Phi( (log(t) - mu) / sigma )

print("\n" + "="*55)
print("SURVIVAL PROBABILITIES (TEST SET)")
print("="*55)

sigma = 1.0
mu_test = model.predict(dtest)   # log(predicted_days)

def p_within(mu, sigma, days):
    return norm.cdf((np.log(days) - mu) / sigma)

p90  = p_within(mu_test, sigma, 90)
p180 = p_within(mu_test, sigma, 180)
p365 = p_within(mu_test, sigma, 365)

pred_days = np.exp(mu_test)   # median predicted days

# Concordance index on observed events only
obs_mask = test_df['event'].values == 1
if obs_mask.sum() > 1:
    from sklearn.metrics import roc_auc_score
    # Higher p90 should correlate with shorter actual time
    # Rank correlation: buyers with event in <90d should score high on p90
    actual_90 = (test_df['time_days'].values < 90).astype(int)
    if actual_90.sum() > 0 and actual_90.sum() < len(actual_90):
        c_90 = roc_auc_score(actual_90, p90)
        print(f"  AUC (actual <90d vs p90):  {c_90:.4f}")
    actual_180 = (test_df['time_days'].values < 180).astype(int)
    if actual_180.sum() > 0 and actual_180.sum() < len(actual_180):
        c_180 = roc_auc_score(actual_180, p180)
        print(f"  AUC (actual <180d vs p180): {c_180:.4f}")
    actual_365 = (test_df['time_days'].values < 365).astype(int)
    if actual_365.sum() > 0 and actual_365.sum() < len(actual_365):
        c_365 = roc_auc_score(actual_365, p365)
        print(f"  AUC (actual <365d vs p365): {c_365:.4f}")

print(f"\n  Median predicted days (test): {np.median(pred_days):.0f}")
print(f"  Mean p(within 90d):  {p90.mean():.3f}")
print(f"  Mean p(within 180d): {p180.mean():.3f}")
print(f"  Mean p(within 365d): {p365.mean():.3f}")

# Star distribution based on p180
thresholds = [0.0, 0.40, 0.55, 0.70, 0.85, 1.01]
stars = pd.cut(p180, bins=thresholds, labels=[1,2,3,4,5], right=False)
print(f"\n  Star distribution (p180, test set):")
for s in [5,4,3,2,1]:
    n = (stars==s).sum()
    if n > 0:
        ev_rate = test_df['event'].values[stars==s].mean()
        print(f"    {s}★: {n:4d}  |  {ev_rate*100:.0f}% have observed competition")

# Feature importance
# Proper importance extraction
scores = model.get_score(importance_type='gain')
imp_vals = [scores.get(f'f{i}', 0.0) for i in range(len(FEATURE_COLS))]
imp = pd.DataFrame({'feature': FEATURE_COLS, 'importance': imp_vals})
imp = imp.sort_values('importance', ascending=False)

print(f"\n{'='*55}")
print("TOP 20 FEATURES BY GAIN")
print("="*55)
print(imp.head(20).to_string(index=False))

# ── 8. Save outputs ───────────────────────────────────────────────────────────
print("\nSaving outputs...")
OUT.mkdir(exist_ok=True)

model.save_model(str(OUT / "survival_model.json"))
imp.to_csv(OUT / "survival_feature_importance.csv", index=False)

# Full prediction table
preds = test_df[['buyer_key','buyer_name','country','cpv_prefix',
                  'ref_date','time_days','event']].copy()
preds['p_90d']       = p90
preds['p_180d']      = p180
preds['p_365d']      = p365
preds['pred_days']   = pred_days
preds['stars']       = pd.cut(p180, bins=thresholds, labels=[1,2,3,4,5], right=False).astype(float)
preds = preds.sort_values('p_180d', ascending=False)
preds.to_csv(OUT / "survival_predictions.csv", index=False)

# Full dataset survival predictions (all buyers, not just test)
dall = xgb.DMatrix(surv[FEATURE_COLS].fillna(0).values.astype(float))
mu_all = model.predict(dall)
surv_out = surv[['buyer_key','buyer_name','country','cpv_prefix','ref_date','time_days','event']].copy()
surv_out['p_90d']     = p_within(mu_all, sigma, 90)
surv_out['p_180d']    = p_within(mu_all, sigma, 180)
surv_out['p_365d']    = p_within(mu_all, sigma, 365)
surv_out['pred_days'] = np.exp(mu_all)
surv_out['stars']     = pd.cut(surv_out['p_180d'], bins=thresholds, labels=[1,2,3,4,5], right=False).astype(float)
surv_out = surv_out.sort_values('p_180d', ascending=False)
surv_out.to_csv(OUT / "all_buyer_predictions.csv", index=False)

summary = {
    'n_buyers_total':   int(len(surv)),
    'n_observed_events': int(surv['event'].sum()),
    'n_censored':       int((surv['event']==0).sum()),
    'n_features':       len(FEATURE_COLS),
    'n_structural_features': len(STRUCT),
    'train_rows': int(len(train_df)),
    'test_rows':  int(len(test_df)),
    'top10_features': imp.head(10)['feature'].tolist(),
}
with open(OUT / "survival_model_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nOutputs saved to {OUT}/")
print("  survival_model.json")
print("  survival_feature_importance.csv")
print("  survival_predictions.csv       (test set)")
print("  all_buyer_predictions.csv      (every buyer in dataset)")
print("  survival_model_summary.json")
print("\nDone.")
