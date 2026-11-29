"""Step 2: one notice table per arena, for the "new publisher" study.

A new actor here is an organisation that starts PUBLISHING medtech contracts (CPV 331* or 33000000): its first
medtech call after a long gap or ever. To predict one, we need organisations that are visible before their
first medtech call, so each arena keeps both medtech notices and the "precursor" notices that name buyers:

  eu  TED medtech notices, Nov 2016 - Nov 2026 (first_iteration step 6)               src ted_med
      TED health building works (45215*), medical-equipment maintenance (50421*) and
      medical IT (48814*) notices, all buyers, Nov 2016 - Nov 2026 (step 10)           src ted_inst
      OpenTender national-portal medtech records, 2016-2024 (step 1)                   src ot_nat
  it  Italy ANAC CIG register: every medtech CIG 2018-2026 (step 19b), and every CIG for
      health building works, equipment maintenance and hospital IT, all buyers          src it_cig, it_inst
      Buyers are keyed by fiscal code (codice fiscale), so there is no name matching.
  fi  Finnish Hilma, every notice of every buyer, 2018-03 - 2023-08 (building_projects)  src hilma

Precursor sources are pulled by CPV, never by buyer, so the candidate set is not chosen with hindsight.
Dates are publication dates (when the notice became public). OpenTender national records are dated by their
first publication for calls and by the latest record date for direct awards and call-offs (known only then).

Names: country + normalised name; within each country, name variants are merged when token-sort similarity
>= 92 and the digit tokens agree ("nr 4" never merges with "nr 5"). The canonical key is the earliest-seen name.

Writes data/notices_{eu,it,fi}.parquet. Buyer names only; no contact data."""
import gzip, json, re
import numpy as np, pandas as pd
from rapidfuzz import process, fuzz
from common import raw_dir, fi_data, DATA, log, norm, cpv_groups, MAIN
from jsonl_compat import read_jsonl

ISO3 = {"AUT": "AT", "BEL": "BE", "BGR": "BG", "HRV": "HR", "CYP": "CY", "CZE": "CZ", "DNK": "DK", "EST": "EE",
        "FIN": "FI", "FRA": "FR", "DEU": "DE", "GRC": "EL", "HUN": "HU", "IRL": "IE", "ITA": "IT", "LVA": "LV",
        "LTU": "LT", "LUX": "LU", "MLT": "MT", "NLD": "NL", "POL": "PL", "PRT": "PT", "ROU": "RO", "SVK": "SK",
        "SVN": "SI", "ESP": "ES", "SWE": "SE", "NOR": "NO", "ISL": "IS", "LIE": "LI", "CHE": "CH", "GBR": "GB",
        "MKD": "MK", "SRB": "RS", "MNE": "ME", "ALB": "AL", "TUR": "TR", "UKR": "UA", "MDA": "MD", "BIH": "BA",
        "GEO": "GE", "ARM": "AM", "XKX": "XK"}
FAM = {"45215": "building", "50421": "maint", "48814": "medit"}


def ted_kind(nt):
    nt = (nt or "").lower()
    if nt.startswith("cn") or nt in ("qu-sy", "subco"):
        return "call"
    if nt.startswith("pin") or nt.startswith("pmc"):
        return "pin"
    if nt == "veat":
        return "direct"
    if "modif" in nt or nt.startswith("corr"):
        return "change"
    if nt.startswith("can"):
        return "award"
    return "other"


def fams(codes):
    return sorted({FAM[c[:5]] for c in codes if str(c)[:5] in FAM})


# ---------------- name merging ----------------
DIGITS = re.compile(r"\d+")


def canonical(df):
    """Map buyer -> canonical buyer within country (earliest-seen name wins)."""
    first = df.groupby("buyer").date.min().sort_values()
    out = {}
    for cc, keys in pd.Series(first.index, index=first.index).groupby(first.index.str[:2]):
        names = [k.split("|", 1)[1] for k in keys]
        canon, canon_keys, canon_digits = [], [], []
        for k, n in zip(keys, names):
            if canon:
                hits = process.extract(n, canon, scorer=fuzz.token_sort_ratio, score_cutoff=92, limit=5)
                d = set(DIGITS.findall(n))
                hit = next((h for h in hits if canon_digits[h[2]] == d), None)
                if hit is not None:
                    out[k] = canon_keys[hit[2]]
                    continue
            canon.append(n); canon_keys.append(k); canon_digits.append(set(DIGITS.findall(n)))
            out[k] = k
    n_merged = sum(1 for k, v in out.items() if k != v)
    log(f"  name merge: {len(out):,} names -> {len(set(out.values())):,} buyers ({n_merged:,} variants merged)")
    return out


# ---------------- EU arena ----------------
def eu():
    t = pd.read_parquet(fi_data("ted_buyer_notices.parquet"),
                        columns=["pub", "kind", "country", "buyer", "buyer_name", "buyer_nuts2", "groups", "eu_funds"])
    t = t.rename(columns={"pub": "date", "buyer_nuts2": "nuts2", "buyer_name": "name"})
    t["country"] = t.country.replace({"GR": "EL", "UK": "GB"})
    t = t.assign(src="ted_med", med=True, fam=[[] for _ in range(len(t))], legal="", activity="")
    t["eu_funds"] = t.eu_funds.fillna(False).astype(bool)
    rows = []
    for r in read_jsonl(raw_dir("ted_inst") / "ted_inst_*.jsonl"):
        cc = ISO3.get((r.get("buyer-country") or [""])[0], (r.get("buyer-country") or [""])[0][:2])
        nm = (r.get("buyer-name") or [None])[0]
        if not nm:
            continue
        cpvs = r.get("classification-cpv") or []
        pp = [p for p in (r.get("place-of-performance") or []) if len(p) >= 4 and p[:2].isalpha() and not p.isalpha()]
        rows.append(dict(date=r["publication-date"][:10], kind=ted_kind(r.get("notice-type")), country=cc,
                         buyer=cc + "|" + (norm(nm) or ""), name=nm, nuts2=pp[0][:4] if pp else None,
                         groups=cpv_groups(cpvs), eu_funds=bool(r.get("eu-funds-programme-lot")), src="ted_inst",
                         med=False, fam=fams(cpvs), legal=",".join(r.get("buyer-legal-type") or []),
                         activity=",".join(r.get("main-activity") or [])))
    ti = pd.DataFrame(rows)
    ti["date"] = pd.to_datetime(ti.date, errors="coerce")
    log(f"eu: TED medtech {len(t):,}, TED precursors {len(ti):,}")
    o = pd.read_parquet(DATA / "ot_records.parquet")
    o = o[o.src.isin(["ot_national", "ot_none"])]
    kind = o.method.map({"open": "call", "limited": "call", "direct": "direct", "calloff": "callof"}).fillna("other")
    o = pd.DataFrame(dict(date=np.where(kind == "call", o.call_date, o.known_date), kind=kind, country=o.country,
                          buyer=o.buyer, name=o.buyer_name, nuts2=None, groups=o.groups, eu_funds=False, src="ot_nat",
                          med=True, fam=[[] for _ in range(len(o))], legal="", activity=""))
    o["date"] = pd.to_datetime(o.date)
    log(f"eu: OpenTender national {len(o):,}")
    d = pd.concat([t, ti, o], ignore_index=True)
    d = d[d.buyer.str.len() > 4].dropna(subset=["date"])
    d = d[d.country != "GB"]   # UK left TED in 2021 (as first_iteration step 7)
    d["buyer"] = d.buyer.map(canonical(d))
    return d


# ---------------- Italy arena ----------------
def it():
    rows, seen = [], set()
    nat = raw_dir("national")
    for f in sorted(nat.glob("it_cig_*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                cig = r["publication-number"]
                if cig in seen:
                    continue
                seen.add(cig)
                bid = (r.get("buyer-identifier") or [""])[0]
                kind = {"cn-standard": "call", "veat": "direct", "callof": "callof"}.get(r.get("notice-type"), "other")
                rows.append(dict(date=r["publication-date"], kind=kind, buyer="IT|" + bid,
                                 name=(r.get("buyer-name") or [""])[0], groups=cpv_groups(r.get("classification-cpv")),
                                 src="it_cig", med=True, fam="", value=_f((r.get("tender-value") or [None])[0]),
                                 pnrr=False, region=r.get("buyer-region"), programme=bool(r.get("programme-cui"))))
                if r.get("delegated") and r.get("delegating-buyer-id"):
                    rows.append(dict(date=r["publication-date"], kind="delegated", buyer="IT|" + r["delegating-buyer-id"],
                                     name=r.get("delegating-buyer-name") or "", groups=rows[-1]["groups"], src="it_deleg",
                                     med=True, fam="", value=np.nan, pnrr=False, region=None, programme=False))
    seen = set()
    for f in sorted(nat.glob("it_inst_*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["cig"] in seen:
                    continue
                seen.add(r["cig"])
                kind = {"cn-standard": "call", "veat": "direct", "callof": "callof"}.get(r.get("kind"), "other")
                rows.append(dict(date=r["publication-date"], kind=kind, buyer="IT|" + (r.get("buyer-identifier") or ""),
                                 name=r.get("buyer-name") or "", groups=[], src="it_inst", med=False,
                                 fam={"building": "building", "maintenance": "maint", "it": "medit"}[r["family"]],
                                 value=_f(r.get("value")), pnrr=bool(r.get("pnrr")), region=None, programme=False))
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d.date, errors="coerce")
    d = d.dropna(subset=["date"])
    d = d[d.buyer.str.len() > 5]
    d["country"] = "IT"
    log(f"it: {len(d):,} rows, {d.buyer.nunique():,} buyers; " + d.src.value_counts().to_dict().__str__())
    return d


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# ---------------- Finland arena ----------------
def fi_fam(codes):
    out = set()
    for c in codes:
        if c[:5] in FAM:
            out.add(FAM[c[:5]])
        elif c.startswith("85"):
            out.add("healthsvc")
        elif c.startswith("336"):
            out.add("pharma")
        elif c.startswith("3369") or c.startswith("38"):
            out.add("lab")
    return sorted(out)


def fi():
    path = MAIN / "building_projects" / "data_raw" / "hilma_notices.jsonl"
    rows = []
    kinds = {"ContractNotices": "call", "NationalNotices": "call", "ContractAwardNotices": "award",
             "PriorInformationNotices": "pin", "Modification": "change"}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("isCorrigendum") or r.get("isCancelled") or not r.get("organisationName"):
                continue
            codes = (r.get("cpvCodes") or "").split()
            nuts = (r.get("nutsCodes") or "").split()
            rows.append(dict(date=r["datePublished"][:10], kind=kinds.get(r.get("mainType"), "other"),
                             buyer="FI|" + (norm(r["organisationName"]) or ""), name=r["organisationName"],
                             groups=cpv_groups(codes), fam=fi_fam(codes), src="hilma", med=bool(cpv_groups(codes)),
                             nuts2=nuts[0][:4] if nuts else None, value=r.get("estimatedValue"),
                             national=bool(r.get("isNationalProcurement")), project=r.get("procurementProjectId")))
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d.date, errors="coerce")
    d = d.dropna(subset=["date"])
    # several notices of one procurement project: keep each kind once per project
    d = d.sort_values("date").drop_duplicates(["project", "kind", "buyer"])
    d["country"] = "FI"
    d["buyer"] = d.buyer.map(canonical(d))
    log(f"fi: {len(d):,} notices, {d.buyer.nunique():,} buyers, medtech {d.med.sum():,}")
    return d


def main():
    for name, fn in (("fi", fi), ("it", it), ("eu", eu)):
        d = fn()
        d.to_parquet(DATA / f"notices_{name}.parquet", index=False)
        log(f"{name}: wrote {len(d):,} rows")
        del d


if __name__ == "__main__":
    main()
