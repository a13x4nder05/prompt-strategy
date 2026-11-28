"""
MedTech Procurement Signal Backtest Analysis
"""
import duckdb

con = duckdb.connect()
con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
DATA = "data/notices.parquet"

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

con.execute(f"""
CREATE OR REPLACE TABLE notices AS
SELECT * FROM read_parquet('{DATA}')
WHERE EXISTS (
    SELECT 1 FROM unnest(cpv_codes) t(cpv) WHERE cpv LIKE '33%'
)
""")

total = con.execute("SELECT COUNT(*), COUNT(DISTINCT tender_id) FROM notices").fetchone()
print(f"MedTech notices: {total[0]}, unique tenders: {total[1]}")

notice_dist = con.execute("""
SELECT notice_type, COUNT(*) FROM notices GROUP BY notice_type ORDER BY 2 DESC
""").fetchall()
print("Notice types:", notice_dist)

# competition notices with cpv_top5 and nuts2
con.execute("""
CREATE OR REPLACE TABLE competitions AS
SELECT
    tender_id,
    buyer_id,
    buyer_name,
    country,
    cpv_codes,
    nuts_codes,
    published_at::DATE AS comp_date,
    LEFT(cpv_codes[1], 5) AS cpv_top5,
    CASE WHEN len(nuts_codes) > 0 THEN LEFT(nuts_codes[1], 4) ELSE NULL END AS nuts2
FROM notices
WHERE notice_type = 'competition'
  AND cpv_codes IS NOT NULL AND len(cpv_codes) > 0
""")

n_comp = con.execute("SELECT COUNT(*) FROM competitions").fetchone()[0]
print(f"Competition notices (MedTech): {n_comp}")

# ═══════════════════════════════════════════════════════════════════════════
# SIGNAL 1: Contract Expiry Prediction
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SIGNAL 1: CONTRACT EXPIRY PREDICTION")
print("=" * 70)

# Extract lots with contract_end from ALL notice types
# (competition notices carry future contract_end; awards also do)
con.execute("""
CREATE OR REPLACE TABLE expiring_contracts AS
SELECT
    n.tender_id,
    n.buyer_id,
    n.buyer_name,
    n.country,
    n.cpv_codes,
    n.published_at::DATE AS notice_date,
    n.notice_type,
    l.contract_end,
    LEFT(n.cpv_codes[1], 5) AS cpv_top5,
    CASE WHEN len(n.nuts_codes) > 0 THEN LEFT(n.nuts_codes[1], 4) ELSE NULL END AS nuts2
FROM notices n,
     UNNEST(n.lots) AS t(l)
WHERE l.contract_end IS NOT NULL
  AND l.contract_end >= '2013-01-01'
  AND l.contract_end <= '2027-12-31'
  AND n.cpv_codes IS NOT NULL AND len(n.cpv_codes) > 0
  AND n.buyer_id IS NOT NULL
GROUP BY ALL
""")

exp_total = con.execute("SELECT COUNT(*), COUNT(DISTINCT tender_id) FROM expiring_contracts").fetchone()
print(f"Expiring contract records: {exp_total[0]}, unique tenders: {exp_total[1]}")

# For each expiring contract, find a competition from same buyer + same CPV5
# published within 365 days BEFORE contract_end (lead signal)
con.execute("""
CREATE OR REPLACE TABLE signal1_matches AS
SELECT
    ec.tender_id AS source_tender,
    ec.buyer_id,
    ec.buyer_name,
    ec.country,
    ec.contract_end,
    ec.cpv_top5,
    ec.notice_date AS source_notice_date,
    c.tender_id AS followon_tender,
    c.comp_date AS followon_date,
    (ec.contract_end - c.comp_date) AS lead_days_before_expiry
FROM expiring_contracts ec
JOIN competitions c
  ON c.buyer_id = ec.buyer_id
  AND c.cpv_top5 = ec.cpv_top5
  AND c.tender_id != ec.tender_id
  AND c.comp_date >= (ec.contract_end - INTERVAL 365 DAY)
  AND c.comp_date <= (ec.contract_end + INTERVAL 180 DAY)
""")

s1_total = con.execute("SELECT COUNT(*), COUNT(DISTINCT source_tender) FROM signal1_matches").fetchone()
print(f"Signal 1 matches: {s1_total[0]} rows, {s1_total[1]} unique source tenders")

exp_unique = con.execute("SELECT COUNT(DISTINCT tender_id) FROM expiring_contracts").fetchone()[0]
hit_tenders = con.execute("SELECT COUNT(DISTINCT source_tender) FROM signal1_matches").fetchone()[0]
hit_rate_s1 = round(hit_tenders / exp_unique * 100, 1) if exp_unique > 0 else 0
print(f"Expiring contracts: {exp_unique}, with follow-on: {hit_tenders}, hit rate: {hit_rate_s1}%")

lead_stats = con.execute("""
SELECT
    percentile_cont(0.5) WITHIN GROUP (ORDER BY lead_days_before_expiry) AS median_lead,
    COUNT(CASE WHEN lead_days_before_expiry > 0 THEN 1 END) AS came_before,
    COUNT(CASE WHEN lead_days_before_expiry <= 0 THEN 1 END) AS came_after
FROM signal1_matches
""").fetchone()
print(f"Lead days (positive = comp appeared before contract expiry): median={lead_stats[0]}")
print(f"  Appeared BEFORE expiry: {lead_stats[1]}, AFTER expiry: {lead_stats[2]}")

# Lead for cases where competition appeared BEFORE expiry (the useful predictive signal)
med_before = con.execute("""
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY lead_days_before_expiry)
FROM signal1_matches WHERE lead_days_before_expiry > 0
""").fetchone()[0]
print(f"  Median lead for 'before expiry' cases: {med_before} days")

print("\n--- Top 3 examples (competition appeared before contract expiry) ---")
examples_s1 = con.execute("""
SELECT DISTINCT ON (source_tender)
    source_tender, followon_tender, buyer_name, country,
    contract_end AS signal_date,
    followon_date AS tender_date,
    lead_days_before_expiry AS days_lead
FROM signal1_matches
WHERE lead_days_before_expiry > 60
ORDER BY lead_days_before_expiry DESC
LIMIT 3
""").fetchall()
for ex in examples_s1:
    print(f"  source_tender: {ex[0]}")
    print(f"  followon_tender: {ex[1]}")
    print(f"  buyer: {ex[2]} ({ex[3]})")
    print(f"  contract_end(signal_date): {ex[4]}, comp_published(tender_date): {ex[5]}, days_lead: {ex[6]}")
    print()

# ═══════════════════════════════════════════════════════════════════════════
# SIGNAL 2: Single-bid Incumbent Weakness
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SIGNAL 2: SINGLE-BID INCUMBENT WEAKNESS")
print("=" * 70)

con.execute("""
CREATE OR REPLACE TABLE single_bid_awards AS
SELECT
    n.tender_id,
    n.buyer_id,
    n.buyer_name,
    n.country,
    n.published_at::DATE AS award_date,
    a.tenders_received,
    a.lot_ref,
    a.company,
    a.value AS award_value,
    LEFT(n.cpv_codes[1], 5) AS cpv_top5,
    CASE WHEN len(n.nuts_codes) > 0 THEN LEFT(n.nuts_codes[1], 4) ELSE NULL END AS nuts2
FROM notices n,
     UNNEST(n.awards) AS t(a)
WHERE a.tenders_received IS NOT NULL
  AND n.notice_type = 'award'
  AND n.cpv_codes IS NOT NULL AND len(n.cpv_codes) > 0
  AND n.buyer_id IS NOT NULL
""")

bid_dist = con.execute("""
SELECT
    CASE WHEN tenders_received = 1 THEN 'single_bid' ELSE 'multi_bid' END AS bid_type,
    COUNT(DISTINCT tender_id) AS tenders,
    COUNT(*) AS award_rows
FROM single_bid_awards
GROUP BY bid_type
""").fetchall()
print("Bid distribution (MedTech award notices):", bid_dist)

con.execute("""
CREATE OR REPLACE TABLE signal2_base AS
SELECT DISTINCT
    sba.tender_id,
    sba.buyer_id,
    sba.buyer_name,
    sba.country,
    sba.cpv_top5,
    sba.nuts2,
    sba.award_date,
    sba.tenders_received,
    CASE WHEN sba.tenders_received = 1 THEN 'single' ELSE 'multi' END AS bid_type,
    EXISTS (
        SELECT 1 FROM competitions c
        WHERE c.buyer_id = sba.buyer_id
          AND c.cpv_top5 = sba.cpv_top5
          AND c.tender_id != sba.tender_id
          AND c.comp_date > sba.award_date
          AND c.comp_date <= (sba.award_date + INTERVAL '3 years')
    ) AS has_followon
FROM single_bid_awards sba
""")

hit_comparison = con.execute("""
SELECT
    bid_type,
    COUNT(DISTINCT tender_id) AS total_tenders,
    SUM(CASE WHEN has_followon THEN 1 ELSE 0 END) AS with_followon,
    ROUND(100.0 * SUM(CASE WHEN has_followon THEN 1 ELSE 0 END) / COUNT(DISTINCT tender_id), 1) AS hit_rate_pct
FROM signal2_base
GROUP BY bid_type
ORDER BY bid_type
""").fetchall()
print("\nHit rate comparison (single vs multi bid, 3yr window):")
for row in hit_comparison:
    print(f"  {row[0]}: {row[1]} tenders, {row[2]} with follow-on, hit_rate={row[3]}%")

# Lead time for single-bid follow-ons
single_lead_rows = con.execute("""
SELECT
    sba.tender_id,
    sba.buyer_id,
    sba.buyer_name,
    sba.country,
    sba.award_date,
    sba.cpv_top5,
    MIN(c.comp_date) AS first_followon_date,
    MIN(c.comp_date) - sba.award_date AS lead_days
FROM single_bid_awards sba
JOIN competitions c
  ON c.buyer_id = sba.buyer_id
  AND c.cpv_top5 = sba.cpv_top5
  AND c.tender_id != sba.tender_id
  AND c.comp_date > sba.award_date
  AND c.comp_date <= (sba.award_date + INTERVAL '3 years')
WHERE sba.tenders_received = 1
GROUP BY sba.tender_id, sba.buyer_id, sba.buyer_name, sba.country, sba.award_date, sba.cpv_top5
""").fetchall()

if single_lead_rows:
    lead_vals = sorted([r[7] for r in single_lead_rows if r[7] is not None])
    median_lead_s2 = lead_vals[len(lead_vals) // 2]
    print(f"\nSingle-bid lead days to follow-on competition: n={len(lead_vals)}, median={median_lead_s2}")

print("\n--- Top 3 examples (single-bid award with follow-on competition) ---")
examples_s2 = con.execute("""
SELECT DISTINCT
    sba.tender_id, sba.buyer_name, sba.country,
    sba.award_date AS signal_date, sba.tenders_received,
    MIN(c.comp_date) AS tender_date,
    MIN(c.comp_date) - sba.award_date AS days_lead,
    MIN(c.tender_id) AS followon_id
FROM single_bid_awards sba
JOIN competitions c
  ON c.buyer_id = sba.buyer_id
  AND c.cpv_top5 = sba.cpv_top5
  AND c.tender_id != sba.tender_id
  AND c.comp_date > sba.award_date
  AND c.comp_date <= (sba.award_date + INTERVAL '3 years')
WHERE sba.tenders_received = 1
GROUP BY sba.tender_id, sba.buyer_name, sba.country, sba.award_date, sba.tenders_received
ORDER BY days_lead
LIMIT 3
""").fetchall()
for ex in examples_s2:
    print(f"  award_tender: {ex[0]}, followon_tender: {ex[7]}")
    print(f"  buyer: {ex[1]} ({ex[2]})")
    print(f"  award_date(signal): {ex[3]}, bids_received: {ex[4]}, comp_date: {ex[5]}, days_lead: {ex[6]}")
    print()

# ═══════════════════════════════════════════════════════════════════════════
# SIGNAL 3: Regional Cascade (Peer Contagion)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SIGNAL 3: REGIONAL CASCADE (PEER CONTAGION)")
print("=" * 70)

con.execute("""
CREATE OR REPLACE TABLE cascade AS
SELECT
    c1.tender_id AS seed_tender,
    c1.buyer_id AS seed_buyer,
    c1.buyer_name AS seed_buyer_name,
    c1.country AS seed_country,
    c1.nuts2 AS nuts2,
    c1.cpv_top5,
    c1.comp_date AS seed_date,
    COUNT(DISTINCT c2.buyer_id) AS follower_buyers,
    COUNT(DISTINCT c2.tender_id) AS follower_tenders,
    MIN(c2.comp_date) AS first_follower_date,
    MIN(c2.comp_date) - c1.comp_date AS days_to_first_follower
FROM competitions c1
JOIN competitions c2
  ON c2.nuts2 = c1.nuts2
  AND c2.cpv_top5 = c1.cpv_top5
  AND c2.buyer_id != c1.buyer_id
  AND c2.comp_date > c1.comp_date
  AND c2.comp_date <= (c1.comp_date + INTERVAL '365 days')
WHERE c1.nuts2 IS NOT NULL
  AND c1.cpv_top5 IS NOT NULL
GROUP BY c1.tender_id, c1.buyer_id, c1.buyer_name, c1.country, c1.nuts2, c1.cpv_top5, c1.comp_date
""")

cascade_total = con.execute("SELECT COUNT(*) FROM cascade").fetchone()[0]
all_seeds = con.execute("""
SELECT COUNT(DISTINCT tender_id) FROM competitions WHERE nuts2 IS NOT NULL AND cpv_top5 IS NOT NULL
""").fetchone()[0]
cascade_rate = round(cascade_total / all_seeds * 100, 1) if all_seeds > 0 else 0
print(f"Seeds with at least one follower in NUTS2 within 365d: {cascade_total} of {all_seeds} ({cascade_rate}%)")

cascade_lead = con.execute("""
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY days_to_first_follower)
FROM cascade WHERE days_to_first_follower IS NOT NULL
""").fetchone()[0]
print(f"Median days to first cascade follower: {cascade_lead}")

print("\n--- Top 10 NUTS2+CPV combinations by cascade strength ---")
top_cascades = con.execute("""
SELECT
    nuts2, cpv_top5,
    COUNT(DISTINCT seed_tender) AS seed_count,
    ROUND(AVG(follower_buyers), 2) AS avg_followers_per_seed,
    ROUND(AVG(days_to_first_follower), 0) AS avg_days_to_first
FROM cascade
GROUP BY nuts2, cpv_top5
HAVING COUNT(DISTINCT seed_tender) >= 2
ORDER BY avg_followers_per_seed DESC
LIMIT 10
""").fetchall()
for row in top_cascades:
    print(f"  NUTS2={row[0]}, CPV5={row[1]}: seeds={row[2]}, avg_followers={row[3]}, avg_days_to_first={row[4]}")

print("\n--- Top 3 examples of cascade events ---")
examples_s3 = con.execute("""
SELECT
    seed_tender, seed_buyer_name, seed_country,
    nuts2, cpv_top5,
    seed_date, first_follower_date, follower_buyers,
    days_to_first_follower
FROM cascade
ORDER BY follower_buyers DESC, days_to_first_follower ASC
LIMIT 3
""").fetchall()
for ex in examples_s3:
    print(f"  seed_tender: {ex[0]}")
    print(f"  buyer: {ex[1]} ({ex[2]}), NUTS2={ex[3]}, CPV5={ex[4]}")
    print(f"  seed_date: {ex[5]}, first_follower_date: {ex[6]}, follower_buyers: {ex[7]}, days: {ex[8]}")
    print()

# ═══════════════════════════════════════════════════════════════════════════
# SIGNAL 4: Buyer Procurement Regularity
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SIGNAL 4: BUYER PROCUREMENT REGULARITY")
print("=" * 70)

con.execute("""
CREATE OR REPLACE TABLE buyer_cpv_history AS
SELECT
    buyer_id,
    buyer_name,
    country,
    cpv_top5,
    COUNT(DISTINCT tender_id) AS tender_count,
    MIN(comp_date) AS first_tender,
    MAX(comp_date) AS last_tender,
    CASE WHEN COUNT(DISTINCT tender_id) >= 2
         THEN (MAX(comp_date) - MIN(comp_date)) / (COUNT(DISTINCT tender_id) - 1)
         ELSE NULL
    END AS avg_interval_days
FROM competitions
WHERE buyer_id IS NOT NULL AND cpv_top5 IS NOT NULL
GROUP BY buyer_id, buyer_name, country, cpv_top5
HAVING COUNT(DISTINCT tender_id) >= 2
""")

regularity_total = con.execute("SELECT COUNT(*) FROM buyer_cpv_history").fetchone()[0]
print(f"Buyer+CPV pairs with 2+ tenders: {regularity_total}")

print("\n--- Top 20 most regular buyer+CPV pairs (3+ tenders, interval 180-2000d) ---")
top_regular = con.execute("""
SELECT
    buyer_name, country, cpv_top5, tender_count,
    first_tender, last_tender,
    avg_interval_days,
    (last_tender + CAST(avg_interval_days AS INTEGER) * INTERVAL '1 day')::DATE AS predicted_next
FROM buyer_cpv_history
WHERE avg_interval_days > 180
  AND avg_interval_days < 2000
  AND tender_count >= 3
ORDER BY tender_count DESC, avg_interval_days
LIMIT 20
""").fetchall()
for row in top_regular:
    print(f"  {row[0][:40]!r} ({row[1]}) CPV={row[2]}: {row[3]} tenders, interval={row[6]:.0f}d, next~{row[7]}")

today_str = "2026-11-28"
upcoming = con.execute(f"""
SELECT COUNT(*) FROM (
SELECT
    buyer_name, cpv_top5,
    (last_tender + CAST(avg_interval_days AS INTEGER) * INTERVAL '1 day')::DATE AS predicted_next
FROM buyer_cpv_history
WHERE avg_interval_days > 180
  AND avg_interval_days < 2000
  AND tender_count >= 2
  AND (last_tender + CAST(avg_interval_days AS INTEGER) * INTERVAL '1 day')::DATE
      BETWEEN '{today_str}'::DATE AND '{today_str}'::DATE + INTERVAL '365 days'
)
""").fetchone()[0]
print(f"\nBuyer+CPV pairs with predicted next tender in next 12 months from {today_str}: {upcoming}")

print("\n--- Top 3 examples with predictions ---")
examples_s4 = con.execute(f"""
SELECT
    buyer_id, buyer_name, country, cpv_top5, tender_count,
    first_tender, last_tender,
    avg_interval_days,
    (last_tender + CAST(avg_interval_days AS INTEGER) * INTERVAL '1 day')::DATE AS predicted_next
FROM buyer_cpv_history
WHERE avg_interval_days > 180
  AND avg_interval_days < 2000
  AND tender_count >= 3
ORDER BY tender_count DESC, avg_interval_days
LIMIT 3
""").fetchall()
for ex in examples_s4:
    print(f"  buyer: {ex[1]!r} ({ex[2]})")
    print(f"  cpv_top5: {ex[3]}, tender_count: {ex[4]}")
    print(f"  first: {ex[5]}, last: {ex[6]}, avg_interval: {ex[7]:.0f}d, predicted_next: {ex[8]}")
    print()

# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FINAL SUMMARY STATS")
print("=" * 70)

s1_n = con.execute("SELECT COUNT(DISTINCT source_tender) FROM signal1_matches").fetchone()[0]
s1_hr = hit_rate_s1
s1_lead_before = con.execute("""
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY lead_days_before_expiry)
FROM signal1_matches WHERE lead_days_before_expiry > 0
""").fetchone()[0]
print(f"S1 - Contract Expiry: backtest_N={exp_unique}, hit_tenders={hit_tenders}, hit_rate={s1_hr}%")
print(f"     median_lead_days(before expiry)={s1_lead_before}d")

s2_summary = con.execute("""
SELECT bid_type,
    COUNT(DISTINCT tender_id) AS n,
    SUM(CASE WHEN has_followon THEN 1 ELSE 0 END) AS hits,
    ROUND(100.0*SUM(CASE WHEN has_followon THEN 1 ELSE 0 END)/COUNT(DISTINCT tender_id),1) AS pct
FROM signal2_base GROUP BY bid_type
""").fetchall()
print(f"S2 - Single-bid Weakness:")
for r in s2_summary:
    print(f"     {r[0]}: N={r[1]}, hits={r[2]}, hit_rate={r[3]}%")
if single_lead_rows:
    print(f"     single-bid median lead to followon: {median_lead_s2}d")

print(f"S3 - Regional Cascade: seeds_with_follower={cascade_total} of {all_seeds} ({cascade_rate}%), median_lead={cascade_lead}d")

print(f"S4 - Buyer Regularity: N={regularity_total} buyer+CPV pairs, {upcoming} active in next 12mo")

print("\nDone.")
