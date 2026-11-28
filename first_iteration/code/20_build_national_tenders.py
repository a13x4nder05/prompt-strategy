"""Step 20: find the national-only medtech tenders, the ones TED never shows.

Input: OpenTender medtech records (step 16) and our TED medtech notices (step 7, UK left out).
A record counts as national-only when OpenTender did not take it from TED (no TED link, no TED notice id:
source "national" or "none") and either
  1. its value is below the EU threshold of that year (no duty to publish on TED; only 2% of the records
     OpenTender took from TED are below it), or
  2. it is above the threshold or has no value, and our TED pull has no notice from the same buyer, in the
     same country, for a shared CPV group, within 45 days of it (any kind: PIN, call, award, VEAT).
Buyer names are matched by exact normalised name or, because portals spell names differently ("Azienda USL
Toscana Centro" vs "AZIENDA UNITA' SANITARIA LOCALE TOSCANA CENTRO"), by a token-set similarity of 90 or
more within the country.
Why not the matcher alone: it finds 96% of the records OpenTender took from TED (recall), but it also
"finds" a TED notice for 46% of below-threshold national records, which are almost never on TED. Big
hospitals publish on TED every few weeks, so buyer + CPV group + date cannot tell two tenders apart, and
TED has no titles before eForms (late 2023) and few values to compare. So rule 2 is conservative: it may
count some national-only tenders above the threshold as being on TED.

Each record also gets
  proc_class   open_call (publicly advertised: open, restricted, simplified, French MAPA, ...),
               invited (negotiated with invited suppliers, no public notice), calloff (order under a
               framework or central purchasing agreement), direct (direct award, negotiated without
               publication), unknown
  below_threshold  value under the EU sub-central supplies threshold of that year (no TED duty)
Scope: 2017 to 2024 (the TED pull starts Nov 2016 and OpenTender ends Dec 2024), same medtech scope as
step 6, UK out. Coverage differs a lot by country, see results/national/coverage_by_country.csv:
national portals are in OpenTender for IT, PT, PL (to 2020), RO, CZ, FR, HR, BG, SI, AT, HU, IE, SK, EE,
CH, ES; the Nordics, DE, BE, GR, LV and others are TED only, so national-only tenders there stay unseen.
Output: data/opentender_medtech.parquet (all records, with flags), data/national_tenders.parquet
(national-only), results/national/*.csv"""
import bisect, glob, gzip, importlib.util, json, pathlib, re
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "national"
RES.mkdir(parents=True, exist_ok=True)
_s = importlib.util.spec_from_file_location("panel", ROOT / "code" / "07_build_buyer_panel.py")
panel = importlib.util.module_from_spec(_s)
_s.loader.exec_module(panel)
norm_name, cpv_groups = panel.norm_name, panel.cpv_groups

WINDOW = 45    # days either side
SIM = 90       # token-set similarity for buyer names
# EU thresholds for supplies and services, sub-central buyers (most hospitals), EUR
THRESHOLD = {2016: 209_000, 2017: 209_000, 2018: 221_000, 2019: 221_000, 2020: 214_000, 2021: 214_000,
             2022: 215_000, 2023: 215_000, 2024: 221_000}

DIRECT = re.compile(r"affidamento diretto|senza previa|negociere fara|sans_pub|without_call|without_pub|"
                    r"bez zve|neg-wo-call|ajuste direto|^wr$|^3$|adjudicaci[oó]n directa|z wolnej|"
                    r"direct award|negotiated without", re.I)
CALLOFF = re.compile(r"accordo quadro|convenzione|acordo.quadro|framework|^7$|^12$|ugovor|rámcov", re.I)
INVITED = re.compile(r"negoziata|cottimo|economia|invit", re.I)
OPEN = re.compile(r"aperta|ristretta|concurso|licitatie|procedura simplificata|cerere de oferta|ouvert|"
                  r"restreint|procedure_adapte|adapt|pt_open|pt_restricted|pt_simplified|otev|zjednodu|^pn$|"
                  r"^po$|^le$|^1$|^2$|^9$|abierto|^open$|restricted|competitive|dialog", re.I)


def proc_class(method, details):
    d = details.strip() if isinstance(details, str) else ""
    if CALLOFF.search(d):
        return "calloff"
    if DIRECT.search(d) and not re.search(r"concurso p[uú]blico", d, re.I):
        return "direct"
    if INVITED.search(d):
        return "invited"
    if OPEN.search(d):
        return "open_call"
    return {"open": "open_call", "selective": "open_call", "limited": "invited", "direct": "direct"}.get(method,
                                                                                                         "unknown")


def load_opentender():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data_raw" / "opentender" / "*.jsonl.gz"))):
        cc = pathlib.Path(f).name[:2]
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                groups = cpv_groups(r["cpvs"])
                dates = [d for d in r["doc_pub_dates"] if d] or [r["date"]]
                rows.append(dict(
                    ocid=r["ocid"], country=cc, date=pd.to_datetime(min(dates), errors="coerce"),
                    source=r["source"], tender_id=r["tender_id"], title=r["title"], groups=groups,
                    buyer_name=r["buyer_name"], buyer_norm=norm_name(r["buyer_name"]),
                    region=(r["buyer_addr"] or {}).get("region"), value=r["value"], currency=r["currency"],
                    method=r["method"], method_details=r["method_details"], n_bids=r["n_bids"] or np.nan,
                    n_awards=len(r["awards"]),
                    suppliers=sorted({s for a in r["awards"] for s in a["suppliers"] if s})))
    d = pd.DataFrame(rows).drop_duplicates("ocid")
    d = d[d.date.between("2017-01-01", "2024-12-31") & d.groups.map(len).gt(0) & d.buyer_norm.notna()].copy()
    d["year"] = d.date.dt.year
    d["country"] = d.country.replace({"GR": "EL"})   # TED and the panel use EL for Greece
    d["buyer"] = d.country + "|" + d.buyer_norm
    d["proc_class"] = [proc_class(m, x) for m, x in zip(d.method, d.method_details)]
    eur = d.currency.isna() | d.currency.eq("EUR")
    d["below_threshold"] = np.where(eur & d.value.notna(), d.value < d.year.map(THRESHOLD), np.nan)
    return d


def buyer_map(ot, ted):
    """OpenTender buyer key -> TED buyer keys with the same or a similar name, within the country."""
    out = {}
    for cc, g in ot.groupby("country"):
        tb = ted.loc[ted.country == cc, ["buyer", "buyer_norm"]].drop_duplicates("buyer")
        tnames = tb.buyer_norm.tolist()
        tkeys = tb.buyer.tolist()
        exact = dict(zip(tnames, tkeys))
        names = g.buyer_norm.drop_duplicates().tolist()
        if not tnames:
            continue
        hits = process.cdist(names, tnames, scorer=fuzz.token_set_ratio, score_cutoff=SIM, workers=-1)
        for i, n in enumerate(names):
            js = np.nonzero(hits[i])[0]
            keys = {tkeys[j] for j in js}
            if n in exact:
                keys.add(exact[n])
            if keys:
                out[f"{cc}|{n}"] = keys
    return out


def main():
    ot = load_opentender()
    ted = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet",
                          columns=["pub", "kind", "country", "buyer", "groups"])
    ted["buyer_norm"] = ted.buyer.str.split("|", n=1).str[1]
    print(f"OpenTender medtech records 2017-24: {len(ot):,}; TED notices: {len(ted):,}")

    idx = {}   # (TED buyer, group) -> sorted publication days
    for b, gs, p in zip(ted.buyer, ted.groups, ted.pub.values.astype("datetime64[D]").astype(np.int64)):
        for g in gs:
            idx.setdefault((b, g), []).append(p)
    for v in idx.values():
        v.sort()
    bmap = buyer_map(ot, ted)
    days = ot.date.values.astype("datetime64[D]").astype(np.int64)
    match = np.zeros(len(ot), bool)
    for i, (b, gs, t) in enumerate(zip(ot.buyer, ot.groups, days)):
        for tb in bmap.get(b, ()):
            for g in gs:
                v = idx.get((tb, g))
                if v and bisect.bisect_right(v, t + WINDOW) > bisect.bisect_left(v, t - WINDOW):
                    match[i] = True
                    break
            if match[i]:
                break
    ot["ted_match"] = match
    ot["buyer_on_ted"] = ot.buyer.isin(bmap.keys())
    ot["national_only"] = ot.source.ne("ted") & (ot.below_threshold.eq(1) | ~ot.ted_match)
    ot.to_parquet(ROOT / "data" / "opentender_medtech.parquet", index=False)
    nat = ot[ot.national_only]
    nat.to_parquet(ROOT / "data" / "national_tenders.parquet", index=False)

    # matcher check on records OpenTender took from TED
    t = ot[ot.source.eq("ted")]
    recall = t.groupby("country").ted_match.mean().rename("matcher_recall_on_ted_records")
    cov = ot.groupby("country").agg(records=("ocid", "size"), from_ted=("source", lambda s: (s == "ted").sum()),
                                    national_source=("source", lambda s: (s == "national").sum()),
                                    no_link=("source", lambda s: (s == "none").sum()),
                                    national_only=("national_only", "sum"),
                                    first_year_national=("year", lambda s: s[ot.loc[s.index, "source"].ne("ted")].min()),
                                    last_year_national=("year", lambda s: s[ot.loc[s.index, "source"].ne("ted")].max()))
    cov = cov.join(recall).sort_values("national_only", ascending=False)
    cov.to_csv(RES / "coverage_by_country.csv")
    by = nat.groupby(["country", "year", "proc_class"]).size().unstack("proc_class", fill_value=0)
    by.to_csv(RES / "national_only_by_country_year_class.csv")
    grp = nat.explode("groups").groupby(["country", "groups"]).size().unstack("groups", fill_value=0)
    grp.to_csv(RES / "national_only_by_country_cpv_group.csv")
    buyers = (nat.groupby("buyer").agg(country=("country", "first"), buyer_name=("buyer_name", "first"),
                                       national_only=("ocid", "size"),
                                       open_calls=("proc_class", lambda s: (s == "open_call").sum()),
                                       below_threshold=("below_threshold", lambda s: (s == 1).sum()),
                                       on_ted=("buyer_on_ted", "first"))
              .sort_values("national_only", ascending=False))
    buyers.to_csv(RES / "national_only_buyers.csv")

    print(cov.to_string())
    print("\nnational-only by procedure class:\n", nat.proc_class.value_counts().to_string())
    print("\nnational-only with a value: below the EU threshold",
          f"{(nat.below_threshold == 1).sum():,} of {nat.below_threshold.notna().sum():,}")
    print(f"buyers with national-only tenders: {nat.buyer.nunique():,}, of which never seen on TED: "
          f"{(~buyers.on_ted).sum():,}")
    print(f"matcher recall on TED-sourced records (all countries): {t.ted_match.mean():.3f}")
    low = ot[ot.source.ne("ted") & ot.below_threshold.eq(1)]
    print(f"matcher 'finds' TED for below-threshold national records (false matches): {low.ted_match.mean():.3f}")


if __name__ == "__main__":
    main()
