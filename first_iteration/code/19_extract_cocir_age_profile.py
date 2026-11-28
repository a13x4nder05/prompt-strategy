"""Step 19: COCIR equipment age profile per country: imaging 2021, 2023 and 2026 editions, radiotherapy 2025.

Why: signal A "equipment cycle end: award year + about 10 years for imaging (COCIR)" (whiteboard step 2).
COCIR's golden rules say at most 10% of an installed base should be over 10 years old; countries with a
large share of old CT, MRI, interventional X-ray, PET or mammography units are under replacement pressure,
so their buyers are more likely to call for those CPV groups (33111 X-ray, 33113 MRI, 33115 CT, 33114/33117
PET and nuclear, 33111650 mammography). The data is per country, so it works as a prior for every buyer
in that country, not a buyer-level trigger.

Source (PDF, COCIR, the European trade association of imaging makers; data from Canon, GE, Philips and
Siemens installed bases):
  2021 edition: shares aged 1-5, 6-10 and 10+ years per country at end 2020, 2018, 2015, 2013, 2011, 2008,
                2006, 2001 and 1998 (tables "Compliance with golden rules", one per modality)
  2023 edition: shares at end 2022 per country (infographics) and units per million inhabitants
  2026 edition: shares at end 2025 for CT, MRI, PET/CT and mammography, and units per million (published
                24 Nov 2026; one PDF per modality). Some PET/CT values are marked confidential.
  Radiotherapy 2025 edition: linacs at end 2024 (Accuray, Elekta, Varian), in COCIR's radiotherapy bands
                0-7, 7-10 and 10+ years (golden rules 58/25/17%; 12 years is end of life).
Parsing notes: the text comes from the PDF text layer. In the 2021 tables a country with fewer than nine
columns is read from the newest year back (assumed: missing columns are the oldest years). In the 2023
infographics a few labels run together ("NETHERLANDSSWITZERLAND") or come after their numbers; three
orphan numbers before a label belong to that label (the first one, if two run together). Density pairs
whose numbers run together are dropped.
The 2026 imaging and 2025 radiotherapy PDFs draw the country names as graphics, so their text layer holds
the numbers but not which country each belongs to. Those values were read from the rendered charts by hand
into data_raw/cocir/cocir_2026_2025_read_from_charts.csv and cocir_density_read_from_charts.csv. This
script checks every hand-read value against the PDF's own text layer (the multiset of numbers must match)
and that each complete row adds up to 98-102%, and stops if either check fails. In those editions Belgium
includes Luxembourg and Italy includes Malta (countries "BE+LU", "IT+MT"); rows with confidential parts
have partial = True.
Output: data_raw/cocir/*.pdf, data/cocir_age_profile.parquet (imaging, country x modality x year),
data/cocir_radiotherapy_age.parquet (linacs, end 2024) and data/cocir_density.parquet (units per million:
2022, 2025 and linacs 2024).
Usage: python 19_extract_cocir_age_profile.py"""
import collections, pathlib, re, requests
import pandas as pd
from pypdf import PdfReader

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "cocir"
RAW.mkdir(parents=True, exist_ok=True)
PDFS = {2021: "https://www.cocir.org/wp-content/uploads/COCIR_Medical_Imaging_Equipment_Age_Profile_Density_-_2021_Edition-1.pdf",
        2023: "https://www.cocir.org/wp-content/uploads/23049_COC_Medical-Imaging_Age-Profile-Density-combined.pdf"}
YEARS_2021 = [2020, 2018, 2015, 2013, 2011, 2008, 2006, 2001, 1998]
ISO = {"AUSTRIA": "AT", "BELGIUM": "BE", "BULGARIA": "BG", "CROATIA": "HR", "CYPRUS": "CY", "CZECH REPUBLIC": "CZ",
       "DENMARK": "DK", "FINLAND": "FI", "FRANCE": "FR", "GERMANY": "DE", "GREECE": "GR", "HUNGARY": "HU",
       "IRELAND": "IE", "ITALY": "IT", "NETHERLANDS": "NL", "NORWAY": "NO", "POLAND": "PL", "PORTUGAL": "PT",
       "ROMANIA": "RO", "SLOVAKIA": "SK", "SLOVENIA": "SI", "SPAIN": "ES", "SWEDEN": "SE", "SWITZERLAND": "CH",
       "UK": "GB", "BALTICS": "EE+LV+LT", "EU 27": "EU27", "LUXEMBOURG": "LU", "ICELAND": "IS", "MALTA": "MT"}
MOD_2021 = {"CT": "CT", "MRI": "MRI", "X-RAY": "XRAY_INTERV", "MI-PET": "PET"}
MOD_2023 = {"CT": "CT", "MRI": "MRI", "X-RAY INTERV.": "XRAY_INTERV", "MI-PET": "PET", "X-RAY MAMMOGRAPHY": "MAMMO"}
CPV = {"CT": "33115", "MRI": "33113", "XRAY_INTERV": "33111", "PET": "33114/33117", "MAMMO": "33111650",
       "LINAC": "33151"}
NEW_PDFS = {"CT": "2026_COC_IB_CT.pdf", "MRI": "2026_COC_IB_MRI.pdf", "PET": "2026_COC_IB_MI-PETCT.pdf",
            "MAMMO": "2026_COC_IB_X-Ray-Mammography-1.pdf", "LINAC": "250901_COC_RT_Age-Profile-Density-v2.pdf"}


def read_from_charts():
    """Hand-read 2026 imaging and 2025 radiotherapy values, checked against each PDF's text layer."""
    for f in NEW_PDFS.values():
        if not (RAW / f).exists():
            r = requests.get("https://www.cocir.org/wp-content/uploads/" + f, headers={"User-Agent": "Mozilla/5.0"},
                             timeout=120)
            r.raise_for_status()
            (RAW / f).write_bytes(r.content)
    age = pd.read_csv(RAW / "cocir_2026_2025_read_from_charts.csv")
    dens = pd.read_csv(RAW / "cocir_density_read_from_charts.csv")
    for mod, f in NEW_PDFS.items():
        text = " ".join(p.extract_text() or "" for p in PdfReader(RAW / f).pages)
        pdf_pct = collections.Counter(int(x) for x in re.findall(r"(\d+)%", text))
        pdf_dec = collections.Counter(float(x.replace(",", ".")) for x in re.findall(r"\b(\d{1,2}[.,]\d)\b", text))
        vals = age.loc[age.modality == mod, ["young", "mid", "old"]].values.ravel()
        mine = collections.Counter(int(v) for v in vals if v == v)
        extra = mine - pdf_pct
        extra_d = collections.Counter(dens.loc[dens.modality == mod, "units_per_million"]) - pdf_dec
        if extra or extra_d:
            raise SystemExit(f"{mod}: hand-read values not in the PDF text: {dict(extra)} {dict(extra_d)}")
    full = age.dropna(subset=["young", "mid", "old"])
    tot = full.young + full.mid + full.old
    bad = full[((tot < 98) | (tot > 102)) & full.partial.isna()]
    if len(bad):
        raise SystemExit(f"rows not adding up to about 100%:\n{bad}")
    age["partial"] = age.partial.eq(1)
    for c in ("young", "mid", "old"):
        age[c] = age[c] / 100
    img = age[age.modality != "LINAC"].rename(columns={"young": "share_1_5", "mid": "share_6_10", "old": "share_10p"})
    rt = age[age.modality == "LINAC"].rename(columns={"young": "share_0_7", "mid": "share_7_10", "old": "share_10p"})
    return img, rt, dens


def pages(edition):
    f = RAW / pathlib.Path(PDFS[edition]).name
    if not f.exists():
        r = requests.get(PDFS[edition], headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
        r.raise_for_status()
        f.write_bytes(r.content)
    return [p.extract_text() or "" for p in PdfReader(f).pages]


def pct(s):
    return float(s.rstrip("%")) / 100


def parse_2021(texts):
    rows = []
    for t in texts:
        m = re.search(r"GOLDEN\s*\n?RULES\n([A-Z-]+)", t.replace(" \n", "\n"))
        if not m or m.group(1).strip() not in MOD_2021:
            continue
        mod = MOD_2021[m.group(1).strip()]
        for line in t.splitlines():
            m = re.match(r"^([A-Za-zÀ-ÿ&().' -]+?)\s+((?:\d+%\s*)+)$", line.strip())
            if not m:
                continue
            name, nums = m.group(1).strip().upper(), re.findall(r"\d+%", m.group(2))
            if name not in ISO or len(nums) % 3:
                continue
            for k in range(len(nums) // 3):
                a, b, c = (pct(x) for x in nums[3 * k:3 * k + 3])
                rows.append({"edition": 2021, "year": YEARS_2021[k], "modality": mod, "country": ISO[name],
                             "share_1_5": a, "share_6_10": b, "share_10p": c})
    return rows


def parse_2023(texts):
    rows, dens = [], []
    names = sorted(ISO, key=len, reverse=True)
    for t in texts:
        toks = [x.strip() for x in t.split("\n") if x.strip()]
        head = next((x for x in toks if x.endswith(" AGE PROFILE")), None)
        if not head or head[:-len(" AGE PROFILE")] not in MOD_2023:
            continue
        mod = MOD_2023[head[:-len(" AGE PROFILE")]]
        # age shares: "<COUNTRY>|10+%|6-10%|1-5%" after "UNITS / COMPLIANCE WITH GOLDEN RULES / EUROPE"
        i = next(k for k, x in enumerate(toks) if "COMPLIANCE WITH GOLDEN RULES" in x)
        seq, pending = toks[i + 1:], []   # the table may come after the density title, so scan to the end
        k = 0
        while k < len(seq):
            x = seq[k]
            if re.fullmatch(r"\d+%", x):
                pending.append(pct(x))
                k += 1
                continue
            label = x.upper()
            parts = []
            while label:   # split run-together labels ("NETHERLANDSSWITZERLAND")
                n = next((n for n in names if label.startswith(n)), None)
                if not n:
                    break
                parts.append(n)
                label = label[len(n):]
            if not parts or label:
                k += 1
                pending = []
                continue
            nxt = [s for s in seq[k + 1:k + 4] if re.fullmatch(r"\d+%", s)]
            if len(pending) == 3 and (len(parts) == 2 or len(nxt) < 3):   # orphan numbers: the first label's
                rows.append((mod, parts[0], pending))
                parts = parts[1:]
            pending = []
            if len(parts) == 1 and len(nxt) == 3:
                rows.append((mod, parts[0], [pct(s) for s in nxt]))
                k += 4
                continue
            k += 1
        # density: "<number>|<COUNTRY>" pairs after "<MOD> DENSITY"
        for a, b in zip(toks, toks[1:]):
            if re.fullmatch(r"\d+,\d", a) and b.upper() in ISO:
                dens.append({"modality": mod, "country": ISO[b.upper()], "units_per_million": float(a.replace(",", "."))})
    out = [{"edition": 2023, "year": 2022, "modality": m, "country": ISO[c],
            "share_10p": v[0], "share_6_10": v[1], "share_1_5": v[2]} for m, c, v in rows]
    return out, dens


def main():
    r21 = parse_2021(pages(2021))
    r23, dens = parse_2023(pages(2023))
    df = pd.DataFrame(r21 + r23).drop_duplicates(["edition", "year", "modality", "country"])
    df["partial"] = False
    df["sum_check"] = (df.share_1_5 + df.share_6_10 + df.share_10p).round(2)
    bad = df[(df.sum_check < 0.97) | (df.sum_check > 1.03)]
    if len(bad):
        print(f"dropping {len(bad)} rows whose shares do not add up to about 100%")
        df = df.drop(bad.index)
    img, rt, dens_new = read_from_charts()
    df = pd.concat([df.drop(columns="sum_check"), img], ignore_index=True)
    df["cpv"] = df.modality.map(CPV)
    df = df.sort_values(["modality", "country", "year"])
    df.to_parquet(ROOT / "data" / "cocir_age_profile.parquet", index=False)
    rt.assign(cpv=CPV["LINAC"]).to_parquet(ROOT / "data" / "cocir_radiotherapy_age.parquet", index=False)
    dens = pd.concat([pd.DataFrame(dens).drop_duplicates().assign(edition=2023, year=2022), dens_new],
                     ignore_index=True)
    dens.to_parquet(ROOT / "data" / "cocir_density.parquet", index=False)
    old = ROOT / "data" / "cocir_density_2022.parquet"
    old.unlink(missing_ok=True)
    print(df.groupby(["edition", "modality"]).country.nunique().to_string())
    print(df[df.year >= 2022].pivot_table(index="country", columns=["modality", "year"], values="share_10p")
          .round(2).to_string())
    print("radiotherapy (end 2024), share 10+ years:")
    print(rt.set_index("country").share_10p.sort_values(ascending=False).to_string())
    print(f"density rows: {len(dens)}")


if __name__ == "__main__":
    main()
