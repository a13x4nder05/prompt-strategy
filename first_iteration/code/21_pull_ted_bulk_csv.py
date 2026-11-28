"""Step 21: pull TED bulk CSV data from EU Open Data Portal.

TED v3 API only returns data from ~2016+. The EU Open Data Portal publishes
annual bulk ZIP+CSV files going back to 2007. This extends our buyer history
by 8 years (2008-2015), dramatically improving buying-clock estimation for
long-cycle buyers (imaging: 10yr, surgical robots: 8yr, lab equipment: 6yr).

Sources (all from data.europa.eu):
- 2016+: ted-contract-award-notices-{YEAR}.zip
- 2008-2015: TED_V2.2_CAN.zip (single combined file, 356 MB)

Output: data_raw/ted_buyer/ted_med_YYYYMM.jsonl  (same format as existing TED data)
OR:     data_raw/national/ted_bulk_YYYY.jsonl     (year-level, faster)

Usage: python 21_pull_ted_bulk_csv.py [start_year] [end_year]
       python 21_pull_ted_bulk_csv.py 2008 2015
"""
import sys, json, re, csv, io, time, pathlib, zipfile, requests

ROOT   = pathlib.Path(__file__).resolve().parents[1]
# Put in national/ folder so 07_build_buyer_panel.py picks it up automatically
OUT    = ROOT / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

MEDTECH_RE = re.compile(r'^(331|3300)')

ANNUAL_URLS = {yr: f"https://data.europa.eu/api/hub/store/data/ted-contract-award-notices-{yr}.zip"
               for yr in range(2016, 2026)}

V22_CAN_URL = "https://data.europa.eu/euodp/repository/ec/dg-grow/mapps/TED_V2.2_CAN.zip"

# TED bulk CAE_TYPE → buyer-type mapping
CAE_TYPE_MAP = {
    "1": "body-pl",    # Ministry / government department
    "2": "body-pl",    # National / federal agency
    "3": "body-pl",    # Regional / local authority
    "4": "body-pl-cga", # Utilities
    "5": "body-pl",    # EU institution
    "6": "body-pl",    # Body governed by public law
    "8": "body-pl",    # Other
}

def parse_date(raw):
    """Parse dates like '30-DEC-15', '2016-01-15', '20160115'."""
    if not raw:
        return None
    raw = str(raw).strip()
    # Format: 15-JAN-16 or 30-DEC-15
    m = re.match(r'(\d{1,2})-([A-Z]+)-(\d{2,4})$', raw)
    if m:
        d, mon, y = m.groups()
        months = {'JAN':'01','FEB':'02','MAR':'03','APR':'04','MAY':'05','JUN':'06',
                  'JUL':'07','AUG':'08','SEP':'09','OCT':'10','NOV':'11','DEC':'12'}
        mm = months.get(mon[:3].upper(), '01')
        yr = y if len(y) == 4 else ('20' + y if int(y) < 50 else '19' + y)
        return f"{yr}-{mm}-{d.zfill(2)}"
    # ISO or compact
    m2 = re.match(r'(\d{4})[-/]?(\d{2})[-/]?(\d{2})', raw)
    if m2:
        return f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}"
    return None


def row_to_notice(row):
    cpv_raw = str(row.get('CPV') or '').strip().replace(' ', '')
    if not MEDTECH_RE.match(cpv_raw):
        return None

    buyer = str(row.get('CAE_NAME') or '').strip()
    if not buyer:
        return None

    pub_date = parse_date(row.get('DT_DISPATCH') or row.get('DT_AWARD') or '')
    if not pub_date:
        return None

    # Normalize CPV to 8 digits
    cpv8 = cpv_raw[:8].ljust(8, '0')

    country = str(row.get('ISO_COUNTRY_CODE') or '').strip().upper()

    buyer_id = str(row.get('CAE_NATIONALID') or '').strip()

    win = str(row.get('WIN_NAME') or '').strip()

    value = None
    for vk in ['AWARD_VALUE_EURO', 'VALUE_EURO']:
        try:
            v = float(str(row.get(vk) or '').replace(',', ''))
            if v > 0:
                value = v
                break
        except (ValueError, TypeError):
            pass

    notice_id = str(row.get('ID_NOTICE_CAN') or row.get('ID_NOTICE_CN') or '').strip()
    if not notice_id:
        return None

    return {
        "publication-number":    f"TED-BULK-{notice_id}",
        "publication-date":      pub_date,
        "notice-type":           "can-standard",
        "notice-subtype":        "ted-bulk-csv",
        "buyer-name":            [buyer],
        "buyer-identifier":      [buyer_id] if buyer_id else [],
        "buyer-country":         [country] if country else [],
        "place-of-performance":  [str(row.get('TAL_LOCATION_NUTS') or '')],
        "classification-cpv":    [cpv8],
        "title-proc":            [str(row.get('TITLE') or row.get('CONTRACT_NUMBER') or '')[:200]],
        "contract-duration-end-date-lot": [],
        "winner-name":           [win] if win else [],
        "winner-identifier":     [],
        "winner-country":        [str(row.get('WIN_COUNTRY_CODE') or '')] if win else [],
        "received-submissions-type-code": [],
        "received-submissions-type-val":  [str(row.get('NUMBER_OFFERS') or '')] if row.get('NUMBER_OFFERS') else [],
        "tender-value":          [str(value)] if value else [],
        "tender-value-cur":      ["EUR"] if value else [],
        "eu-funds-programme-lot": [],
        "renewal-maximum-lot":    [],
        "framework-agreement-lot": ["Y" if row.get('B_FRA_AGREEMENT') == 'Y' else "N"],
        "_source": "ted-bulk-csv",
    }


def process_csv_stream(fh, out_file, year_filter=None):
    """Stream a CSV, extract MedTech, write to out_file. Returns count."""
    reader = csv.DictReader(io.TextIOWrapper(fh, encoding='utf-8-sig', errors='replace'))

    by_year = {}
    n = 0
    for row in reader:
        notice = row_to_notice(row)
        if notice is None:
            continue
        yr = notice['publication-date'][:4]
        if year_filter and yr not in year_filter:
            continue
        by_year.setdefault(yr, []).append(notice)
        n += 1

    return by_year, n


def download_year(year):
    url = ANNUAL_URLS.get(year)
    if not url:
        return 0

    out_file = OUT / f"ted_bulk_{year}.jsonl"
    if (out_file.exists() and out_file.stat().st_size > 500) or out_file.with_suffix(".jsonl.gz").exists():
        print(f"  {year}: already done, skip")
        return -1

    print(f"  {year}: downloading {url[-30:]}...")
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            break
        except Exception as e:
            if attempt == 2:
                print(f"  {year}: FAILED — {e}")
                return 0
            time.sleep(5)

    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        csv_name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(csv_name) as f:
            by_year, n = process_csv_stream(f, out_file, year_filter={str(year)})

        rows = by_year.get(str(year), [])
        with open(out_file, 'w', encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"  {year}: {n:,} MedTech notices written")
        return n
    except Exception as e:
        print(f"  {year}: parse error — {e}")
        return 0


def download_v22_can(start_year=2008, end_year=2015):
    """Download and extract 2009-2015 V2.2 CAN file (356 MB compressed)."""
    year_filter = {str(y) for y in range(start_year, end_year + 1)}

    # Always re-process — the initial run had a bug where years overwrote each other
    missing = year_filter

    print(f"  Downloading V2.2 CAN ({V22_CAN_URL[-40:]}), 356 MB compressed...")
    for attempt in range(3):
        try:
            r = requests.get(V22_CAN_URL, timeout=600)
            r.raise_for_status()
            break
        except Exception as e:
            if attempt == 2:
                print(f"  V2.2 CAN: FAILED — {e}")
                return
            time.sleep(10)

    print(f"  Downloaded {len(r.content)/1e6:.0f} MB, extracting...")
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        csv_files = [n for n in z.namelist() if n.endswith('.csv')]
        print(f"  CSV files in zip: {csv_files}")

        # Accumulate across ALL csv files before writing (each csv may have cross-year rows)
        all_by_year = {}
        total = 0
        for csv_name in csv_files:
            with z.open(csv_name) as f:
                by_year, n = process_csv_stream(f, None, year_filter=missing)
            for yr, rows in by_year.items():
                all_by_year.setdefault(yr, []).extend(rows)
            total += n

        # Write one file per year (deduplicated by publication-number)
        for yr, rows in sorted(all_by_year.items()):
            seen = set()
            deduped = []
            for row in rows:
                k = row["publication-number"]
                if k not in seen:
                    seen.add(k)
                    deduped.append(row)
            out_file = OUT / f"ted_bulk_{yr}.jsonl"
            with open(out_file, 'w', encoding="utf-8") as fh:
                for row in deduped:
                    fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(f"    {yr}: {len(deduped):,} MedTech notices")

        print(f"  V2.2 CAN done: {total:,} total MedTech notices")
    except Exception as e:
        print(f"  V2.2 CAN parse error — {e}")
        import traceback; traceback.print_exc()


if __name__ == "__main__":
    start_year = int(sys.argv[1]) if len(sys.argv) > 1 else 2008
    end_year   = int(sys.argv[2]) if len(sys.argv) > 2 else 2015

    print(f"Pulling TED bulk CSV {start_year}–{end_year}...")

    if start_year <= 2015:
        # Use the combined V2.2 CAN file for pre-2016 data
        actual_end = min(end_year, 2015)
        download_v22_can(start_year, actual_end)

    if end_year >= 2016:
        actual_start = max(start_year, 2016)
        for yr in range(actual_start, end_year + 1):
            download_year(yr)

    print(f"\nDone. Output: {OUT}")
    print("Run 07_build_buyer_panel.py to rebuild the training panel.")
