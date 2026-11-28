#!/usr/bin/env python3
"""
MedTech Signal Feature Extractor
PromptHack 05 — Win before the tender drops

Produces signal_features.csv for probability model training.
One row per buyer x CPV x evaluation_point.
"""

import duckdb
import json
import random
import pandas as pd
import numpy as np
from datetime import date, timedelta
from collections import defaultdict

TODAY = date(2026, 11, 28)
ROOT         = '/mnt/c/Users/hanne/prompt-strategy/training-data'
NOTICES_PATH = f'{ROOT}/raw/notices.parquet'
OUT_PATH     = f'{ROOT}/pipeline/signal_features.csv'

MEDTECH_PREFIXES = {
    '33100', '33110', '33111', '33112', '33113', '33115',
    '33140', '33141', '33150', '33160', '33170', '33180', '33190',
}
MAINTENANCE_PREFIX = '50421'

MDR_DEADLINES = {
    '33150': date(2026, 5, 26),
    '33110': date(2027, 12, 31),
    '33111': date(2027, 12, 31),
    '33112': date(2027, 12, 31),
    '33113': date(2027, 12, 31),
    '33115': date(2027, 12, 31),
    '33170': date(2027, 12, 31),
    '33140': date(2027, 12, 31),
    '33141': date(2027, 12, 31),
    '33100': date(2027, 12, 31),
    '33160': date(2028, 5, 26),
    '33190': date(2028, 5, 26),
    '33180': date(2028, 5, 26),
}

RRF_HIGH        = {'PL', 'RO', 'IT', 'ES', 'GR', 'HR', 'PT'}
RRF_DEADLINE    = date(2026, 12, 31)
Q4_HIGH         = {'CZ', 'HR', 'ES', 'SE', 'SK'}
Q2_HIGH         = {'FI'}
NEG_SAMPLES_PER_BUYER = 3  # eval_dates sampled per negative buyer+CPV


# ── helpers ──────────────────────────────────────────────────────────────────

def _iter_cpv(cpv_codes):
    if cpv_codes is None:
        return []
    try:
        return list(cpv_codes)  # works for list, tuple, numpy array
    except TypeError:
        return [cpv_codes]

def extract_cpv_prefix(cpv_codes):
    for c in _iter_cpv(cpv_codes):
        # codes like '33140000-4' or '33140000'
        s = str(c).strip().split('-')[0][:5]
        if s in MEDTECH_PREFIXES:
            return s
    return None

def has_maintenance_cpv(cpv_codes):
    for c in _iter_cpv(cpv_codes):
        s = str(c).strip().split('-')[0][:5]
        if s == MAINTENANCE_PREFIX:
            return True
    return False

def parse_json_col(val):
    if val is None:
        return []
    try:
        lst = list(val)  # numpy array or list
        return lst
    except TypeError:
        pass
    try:
        return json.loads(val)
    except Exception:
        return []

def to_date(val):
    if val is None:
        return None
    if isinstance(val, date):
        return val
    try:
        return pd.to_datetime(val).date()
    except Exception:
        return None

def get_nuts2(nuts_codes):
    if nuts_codes is None:
        return None
    try:
        codes = list(nuts_codes)
    except TypeError:
        codes = [nuts_codes]
    for c in codes:
        s = str(c).strip()
        if len(s) >= 4:
            return s[:4]
    return None

def q_pressure(country, eval_dt):
    m = eval_dt.month
    if country in Q4_HIGH and m in (10, 11, 12):
        return 1
    if country in Q2_HIGH and m in (3, 4, 5, 6):
        return 1
    return 0


# ── load & prepare ────────────────────────────────────────────────────────────

def load_notices():
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{NOTICES_PATH}')").df()
    df['pub_date'] = pd.to_datetime(df['published_at']).dt.date
    df['cpv_prefix'] = df['cpv_codes'].apply(extract_cpv_prefix)
    df['is_maintenance'] = df['cpv_codes'].apply(has_maintenance_cpv)
    df['buyer_key'] = df['buyer_id'].fillna(df['buyer_name'])
    df['nuts2'] = df['nuts_codes'].apply(get_nuts2)
    return df

def build_contract_expiries(df):
    """Return dict: (buyer_key, cpv_prefix) -> list of (contract_end_date, lot)"""
    award_df = df[(df['notice_type'] == 'award') & df['cpv_prefix'].notna()]
    expiries = defaultdict(list)
    for _, row in award_df.iterrows():
        lots = parse_json_col(row.get('lots'))
        for lot in lots:
            end = to_date(lot.get('contract_end') or lot.get('contract_end_date'))
            if end:
                key = (row['buyer_key'], row['cpv_prefix'])
                expiries[key].append({
                    'contract_end': end,
                    'value': lot.get('value'),
                    'currency': lot.get('currency'),
                    'award_pub_date': row['pub_date'],
                    'tender_id': row['tender_id'],
                })
    return expiries

def build_buyer_cycles(df):
    """Return dict: (buyer_key, cpv_prefix) -> list of comp dates (sorted)"""
    comp_df = df[(df['notice_type'] == 'competition') & df['cpv_prefix'].notna()]
    cycles = defaultdict(list)
    for _, row in comp_df.iterrows():
        cycles[(row['buyer_key'], row['cpv_prefix'])].append(row['pub_date'])
    for k in cycles:
        cycles[k] = sorted(cycles[k])
    return cycles

def build_pins(df):
    """Return dict: (buyer_key, cpv_prefix) -> list of PIN dates"""
    pin_df = df[(df['notice_type'] == 'prior_info') & df['cpv_prefix'].notna()]
    pins = defaultdict(list)
    for _, row in pin_df.iterrows():
        pins[(row['buyer_key'], row['cpv_prefix'])].append(row['pub_date'])
    return pins

def build_modifications(df):
    """Return dict: (buyer_key, cpv_prefix, year) -> mod_count"""
    mod_df = df[(df['notice_type'] == 'modification') & df['cpv_prefix'].notna()]
    counts = defaultdict(int)
    for _, row in mod_df.iterrows():
        key = (row['buyer_key'], row['cpv_prefix'], row['pub_date'].year)
        counts[key] += 1
    return counts

def build_single_bids(df):
    """Return set of (buyer_key, cpv_prefix) with at least one single-bid award."""
    award_df = df[(df['notice_type'] == 'award') & df['cpv_prefix'].notna()]
    sb = set()
    for _, row in award_df.iterrows():
        awards = parse_json_col(row.get('awards'))
        if any(a.get('tenders_received') == 1 for a in awards):
            sb.add((row['buyer_key'], row['cpv_prefix']))
    return sb

def build_maintenance_buyers(df):
    """Return dict: buyer_key -> list of maintenance dates"""
    maint = df[df['is_maintenance'] & (df['notice_type'].isin(['competition', 'award']))]
    result = defaultdict(list)
    for _, row in maint.iterrows():
        result[row['buyer_key']].append(row['pub_date'])
    return result

def build_last_awards(df):
    """Return dict: (buyer_key, cpv_prefix) -> list of award dates sorted asc"""
    award_df = df[(df['notice_type'] == 'award') & df['cpv_prefix'].notna()]
    result = defaultdict(list)
    for _, row in award_df.iterrows():
        result[(row['buyer_key'], row['cpv_prefix'])].append(row['pub_date'])
    for k in result:
        result[k] = sorted(result[k])
    return result

def build_hhi(df):
    """Return dict: (buyer_key, cpv_prefix) -> HHI score 0-1.
    HHI = sum of squared supplier market shares. 1.0 = single vendor lock."""
    award_df = df[(df['notice_type'] == 'award') & df['cpv_prefix'].notna()]
    # (buyer_key, cpv_prefix) -> {supplier_id -> award_count}
    counts = defaultdict(lambda: defaultdict(int))
    for _, row in award_df.iterrows():
        awards = parse_json_col(row.get('awards'))
        for a in awards:
            sid = a.get('company_id') or a.get('company') or 'unknown'
            counts[(row['buyer_key'], row['cpv_prefix'])][sid] += 1
    hhi = {}
    for key, supplier_counts in counts.items():
        total = sum(supplier_counts.values())
        if total == 0:
            continue
        hhi[key] = sum((n / total) ** 2 for n in supplier_counts.values())
    return hhi

def build_modification_counts(df):
    """Return dict: (buyer_key, cpv_prefix) -> sorted list of modification dates"""
    mod_df = df[(df['notice_type'] == 'modification') & df['cpv_prefix'].notna()]
    result = defaultdict(list)
    for _, row in mod_df.iterrows():
        result[(row['buyer_key'], row['cpv_prefix'])].append(row['pub_date'])
    for k in result:
        result[k] = sorted(result[k])
    return result

def build_regional_index(df):
    """Return dict: (country, cpv_prefix) -> sorted list of competition dates.
    Used to count regional activity as of any eval_date without future leakage."""
    comp_df = df[(df['notice_type'] == 'competition') & df['cpv_prefix'].notna()]
    result = defaultdict(list)
    for _, row in comp_df.iterrows():
        result[(row['country'], row['cpv_prefix'])].append(row['pub_date'])
    for k in result:
        result[k] = sorted(result[k])
    return result

def count_before(sorted_dates, eval_date, window_days):
    """Count dates in (eval_date - window_days, eval_date]. Binary search."""
    import bisect
    cutoff = eval_date - timedelta(days=window_days)
    lo = bisect.bisect_right(sorted_dates, cutoff)
    hi = bisect.bisect_right(sorted_dates, eval_date)
    return hi - lo


# ── feature computation at a point in time ───────────────────────────────────

def compute_features(buyer_key, cpv_prefix, country, eval_date,
                     pins, expiries, cycles, mods, single_bids,
                     maint_buyers, last_awards, hhi, mod_dates, regional_idx):

    row = {
        'buyer_key': buyer_key,
        'country': country,
        'cpv_prefix': cpv_prefix,
        'eval_date': eval_date,
    }

    # Signal 1: PIN — most recent PIN before eval_date
    pin_dates = [d for d in pins.get((buyer_key, cpv_prefix), []) if d <= eval_date]
    row['signal_pin_days'] = (eval_date - max(pin_dates)).days if pin_dates else None

    # Signal 2: Contract expiry — nearest future expiry as of eval_date
    exp_list = [
        e for e in expiries.get((buyer_key, cpv_prefix), [])
        if e['contract_end'] >= eval_date
    ]
    if exp_list:
        nearest = min(exp_list, key=lambda e: e['contract_end'])
        row['signal_expiry_days'] = (nearest['contract_end'] - eval_date).days
        row['signal_expiry_value'] = nearest.get('value')
        row['signal_expiry_currency'] = nearest.get('currency')
    else:
        row['signal_expiry_days'] = None
        row['signal_expiry_value'] = None
        row['signal_expiry_currency'] = None

    # Signal 3: Buyer procurement cycle
    comp_dates_before = [d for d in cycles.get((buyer_key, cpv_prefix), []) if d < eval_date]
    if len(comp_dates_before) >= 2:
        intervals = [(comp_dates_before[i+1] - comp_dates_before[i]).days
                     for i in range(len(comp_dates_before)-1)]
        median_interval = int(np.median(intervals))
        predicted_next = comp_dates_before[-1] + timedelta(days=median_interval)
        row['signal_cycle_days'] = (predicted_next - eval_date).days
        row['signal_cycle_interval'] = median_interval
        row['signal_cycle_n_tenders'] = len(comp_dates_before)
    else:
        row['signal_cycle_days'] = None
        row['signal_cycle_interval'] = None
        row['signal_cycle_n_tenders'] = len(comp_dates_before) if comp_dates_before else 0

    # Signal 4: MDR deadline
    mdr_deadline = MDR_DEADLINES.get(cpv_prefix)
    row['signal_mdr_days'] = (mdr_deadline - eval_date).days if mdr_deadline else None

    # Amplifier: single bid
    row['amp_single_bid'] = 1 if (buyer_key, cpv_prefix) in single_bids else 0

    # Amplifier: modification count in past 12 months
    year = eval_date.year
    mods_this_year = mods.get((buyer_key, cpv_prefix, year), 0)
    mods_last_year = mods.get((buyer_key, cpv_prefix, year - 1), 0)
    row['amp_mod_count'] = mods_this_year + mods_last_year

    # Amplifier: days since last award
    past_awards = [d for d in last_awards.get((buyer_key, cpv_prefix), []) if d <= eval_date]
    row['amp_days_since_award'] = (eval_date - past_awards[-1]).days if past_awards else None

    # Amplifier: maintenance buyer
    maint_dates = [d for d in maint_buyers.get(buyer_key, []) if d <= eval_date]
    maint_recent = [d for d in maint_dates if (eval_date - d).days <= 365]
    row['amp_maintenance_buyer'] = 1 if maint_recent else 0

    # Amplifier: RRF country
    row['amp_rrf_country'] = 1 if country in RRF_HIGH else 0

    # Amplifier: fiscal pressure
    row['amp_q_pressure'] = q_pressure(country, eval_date)

    # ── HHI (supplier concentration) ──────────────────────────────────────────
    # 1.0 = single vendor lock, ~0.1 = many competing suppliers
    row['hhi'] = hhi.get((buyer_key, cpv_prefix), None)

    # ── Modification count in past 12 months (time-gated) ─────────────────────
    cutoff_12m = eval_date - timedelta(days=365)
    all_mods = mod_dates.get((buyer_key, cpv_prefix), [])
    row['modification_count_12m'] = sum(1 for d in all_mods if cutoff_12m < d <= eval_date)

    # ── Contract expiry binary flags ───────────────────────────────────────────
    exp_days = row.get('signal_expiry_days')
    row['contract_end_in_365d'] = 1 if exp_days is not None and 0 < exp_days <= 365 else 0
    row['contract_end_in_180d'] = 1 if exp_days is not None and 0 < exp_days <= 180 else 0

    # ── Regional cascade signals (time-gated, no future leakage) ──────────────
    row['region_same_cpv_90d']  = count_before(regional_idx.get((country, cpv_prefix), []), eval_date, 90)
    row['region_same_cpv_180d'] = count_before(regional_idx.get((country, cpv_prefix), []), eval_date, 180)
    row['region_same_cpv_365d'] = count_before(regional_idx.get((country, cpv_prefix), []), eval_date, 365)

    # ── Temporal features (inline — no merge needed, always populated) ──
    row['eval_month']           = eval_date.month
    row['eval_quarter']         = (eval_date.month - 1) // 3 + 1
    year_end = date(eval_date.year, 12, 31)
    row['days_to_year_end']     = (year_end - eval_date).days
    row['days_since_year_start']= (eval_date - date(eval_date.year, 1, 1)).days

    mdr_deadline = MDR_DEADLINES.get(cpv_prefix)
    if mdr_deadline:
        days_left = (mdr_deadline - eval_date).days
        row['mdr_days_remaining']       = days_left
        row['mdr_deadline_within_365d'] = 1 if 0 < days_left <= 365 else 0
        row['mdr_deadline_within_180d'] = 1 if 0 < days_left <= 180 else 0
        row['mdr_past_deadline']        = 1 if days_left <= 0 else 0
    else:
        row['mdr_days_remaining']       = None
        row['mdr_deadline_within_365d'] = 0
        row['mdr_deadline_within_180d'] = 0
        row['mdr_past_deadline']        = 0

    if country in RRF_HIGH:
        row['rrf_days_to_deadline'] = (RRF_DEADLINE - eval_date).days
    else:
        row['rrf_days_to_deadline'] = None

    return row


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading notices...")
    df = load_notices()
    print(f"  {len(df)} notices loaded")

    print("Building lookup structures...")
    pins         = build_pins(df)
    expiries     = build_contract_expiries(df)
    cycles       = build_buyer_cycles(df)
    mods         = build_modifications(df)
    single_bids  = build_single_bids(df)
    maint_buyers = build_maintenance_buyers(df)
    last_awards  = build_last_awards(df)
    hhi          = build_hhi(df)
    mod_dates    = build_modification_counts(df)
    regional_idx = build_regional_index(df)
    print(f"  HHI computed for {len(hhi):,} buyer+CPV pairs")
    print(f"  Regional index: {sum(len(v) for v in regional_idx.values()):,} competition dates indexed")

    # All competition notices = positive labels
    comp_df = df[(df['notice_type'] == 'competition') & df['cpv_prefix'].notna()].copy()
    print(f"  {len(comp_df)} competition notices (positive labels)")

    rows = []
    pos_eval_dates = []  # collect to sample for negatives

    # ── Positive examples ────────────────────────────────────────
    # For each competition, evaluate at 90 / 180 / 365 days before it
    print("Generating positive examples...")
    for _, comp_row in comp_df.iterrows():
        buyer_key  = comp_row['buyer_key']
        cpv_prefix = comp_row['cpv_prefix']
        country    = comp_row['country']
        comp_date  = comp_row['pub_date']

        for horizon in [90, 180, 365]:
            eval_date = comp_date - timedelta(days=horizon)
            if eval_date < date(2012, 1, 1):
                continue

            feat = compute_features(
                buyer_key, cpv_prefix, country, eval_date,
                pins, expiries, cycles, mods, single_bids, maint_buyers, last_awards,
                hhi, mod_dates, regional_idx
            )
            feat['buyer_name']      = comp_row['buyer_name']
            feat['nuts2']           = comp_row['nuts2']
            feat['horizon_days']    = horizon
            feat['label_tender_appeared'] = 1
            feat['label_tender_date']     = str(comp_date)
            feat['source_tender_id']      = comp_row['tender_id']
            rows.append(feat)
            pos_eval_dates.append((eval_date, horizon))

    # ── Negative examples ────────────────────────────────────────
    # Buyer+CPV pairs with awards but NO competition anywhere in the dataset.
    # FIX: evaluate at sampled historical dates (same distribution as positives)
    # so eval_date cannot distinguish label=1 from label=0.
    print("Generating negative examples...")
    random.seed(42)
    award_df = df[(df['notice_type'] == 'award') & df['cpv_prefix'].notna()]
    comp_keys = set(zip(comp_df['buyer_key'], comp_df['cpv_prefix']))

    seen_neg = set()
    for _, award_row in award_df.iterrows():
        buyer_key  = award_row['buyer_key']
        cpv_prefix = award_row['cpv_prefix']
        key = (buyer_key, cpv_prefix)

        if key in comp_keys or key in seen_neg:
            continue
        seen_neg.add(key)

        # Sample NEG_SAMPLES_PER_BUYER (eval_date, horizon) pairs from positive pool.
        # Only sample dates where no competition exists for this buyer+CPV.
        samples = random.choices(pos_eval_dates, k=NEG_SAMPLES_PER_BUYER)
        for eval_date, horizon in samples:
            feat = compute_features(
                buyer_key, cpv_prefix, award_row['country'], eval_date,
                pins, expiries, cycles, mods, single_bids, maint_buyers, last_awards,
                hhi, mod_dates, regional_idx
            )
            feat['buyer_name']            = award_row['buyer_name']
            feat['nuts2']                 = award_row['nuts2']
            feat['horizon_days']          = horizon
            feat['label_tender_appeared'] = 0
            feat['label_tender_date']     = None
            feat['source_tender_id']      = award_row['tender_id']
            rows.append(feat)

    out = pd.DataFrame(rows)

    # Column order
    id_cols  = ['buyer_key', 'buyer_name', 'country', 'cpv_prefix', 'nuts2', 'eval_date', 'horizon_days']
    sig_cols = ['signal_pin_days', 'signal_expiry_days', 'signal_expiry_value',
                'signal_expiry_currency', 'signal_cycle_days', 'signal_cycle_interval',
                'signal_cycle_n_tenders', 'signal_mdr_days']
    amp_cols = ['amp_single_bid', 'amp_mod_count', 'amp_days_since_award',
                'amp_maintenance_buyer', 'amp_rrf_country', 'amp_q_pressure']
    new_cols = ['hhi', 'modification_count_12m', 'contract_end_in_365d', 'contract_end_in_180d',
                'region_same_cpv_90d', 'region_same_cpv_180d', 'region_same_cpv_365d']
    tmp_cols = ['eval_month', 'eval_quarter', 'days_to_year_end', 'days_since_year_start',
                'mdr_days_remaining', 'mdr_deadline_within_365d', 'mdr_deadline_within_180d',
                'mdr_past_deadline', 'rrf_days_to_deadline']
    lbl_cols = ['label_tender_appeared', 'label_tender_date', 'source_tender_id']

    ordered = [c for c in id_cols + sig_cols + amp_cols + new_cols + tmp_cols + lbl_cols if c in out.columns]
    out = out[ordered]

    out.to_csv(OUT_PATH, index=False)
    print(f"\nDone. {len(out)} rows written to {OUT_PATH}")

    # Summary
    pos = out[out['label_tender_appeared'] == 1]
    neg = out[out['label_tender_appeared'] == 0]
    print(f"  Positive examples: {len(pos)} ({len(pos[pos['horizon_days']==90])} @90d, "
          f"{len(pos[pos['horizon_days']==180])} @180d, {len(pos[pos['horizon_days']==365])} @365d)")
    print(f"  Negative examples: {len(neg)}")

    print("\nSignal coverage (% of rows where signal fired):")
    for col in sig_cols:
        if col in out.columns:
            pct = out[col].notna().mean() * 100
            print(f"  {col:35}: {pct:.1f}%")

    print("\nAmplifier stats:")
    for col in amp_cols:
        if col in out.columns:
            pct = (out[col] > 0).mean() * 100
            print(f"  {col:35}: {pct:.1f}% active")


if __name__ == '__main__':
    main()
