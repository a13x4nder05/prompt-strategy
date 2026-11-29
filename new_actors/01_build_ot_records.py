"""Step 1: OpenTender medtech records (CPV 331* or 33000000), one row per record, from the raw OCDS files
(first_iteration step 16), 2016-2025, 30 countries, national portals and TED. Used in step 2 as the
"active on a national portal" history of buyers that may later publish on TED.

Time safety: a record is dated when it became public, the LATEST of the record's release date, its award dates
and its document publication dates. Step 20 dates OpenTender records by their first publication (the call),
which would reveal an award months early; here the call date is kept separately (`call_date`) and
is used only for demand features (a call is public when published).

Writes data/ot_records.parquet. No contact data is read or written."""
import gzip, json, re
import numpy as np, pandas as pd
from common import raw_dir, DATA, log, norm, cpv_groups

def mclass(method, details):
    d = (details or "").lower()
    if re.search(r"without|f03_award|negotiated_without|direct|affidamento|ajuste|outright|bez", d) or method == "direct":
        return "direct"
    if re.search(r"framework|call.?off|accordo|adesione|acuerdo|convenzione|minicomp", d):
        return "calloff"
    if method in ("open", "selective"):
        return "open"
    if method == "limited":
        return "limited"
    return "unknown"


def opentender():
    recs = []
    for f in sorted(raw_dir("opentender").glob("*.jsonl.gz")):
        cc = f.name[:2].replace("GR", "EL")
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                gs = cpv_groups(r.get("cpvs"))
                if not gs or not r.get("buyer_name"):
                    continue
                aw = r.get("awards") or []
                dates = [d for d in (r.get("doc_pub_dates") or []) if d] + [a.get("date") for a in aw if a.get("date")]
                if r.get("date"):
                    dates.append(r["date"])
                if not dates:
                    continue
                sups = sorted({s for a in aw for s in (a.get("suppliers") or []) if s})
                pubs = [d for d in (r.get("doc_pub_dates") or []) if d] or [r.get("date")]
                recs.append(dict(rec=r["ocid"], country=cc, buyer_name=r["buyer_name"], groups=gs,
                                 call_date=min(d for d in pubs if d), known_date=max(dates),
                                 src="ot_" + (r.get("source") or "none"), method=mclass(r.get("method"), r.get("method_details")),
                                 value=r.get("value") if (r.get("currency") in (None, "EUR")) else np.nan,
                                 n_bids=r.get("n_bids") or np.nan, n_lots=r.get("n_lots") or np.nan,
                                 suppliers=sups, n_awards=len(aw)))
    d = pd.DataFrame(recs).drop_duplicates("rec")
    for c in ("call_date", "known_date"):
        d[c] = pd.to_datetime(d[c].str[:10], errors="coerce")
    d = d.dropna(subset=["call_date", "known_date"])
    d["buyer"] = d.country + "|" + d.buyer_name.map(norm).fillna("")
    d["n_sup"] = d.suppliers.map(len)
    log(f"OpenTender: {len(d):,} medtech records, {(d.n_sup > 0).sum():,} with winners, "
        f"{d.call_date.min().date()}..{d.known_date.max().date()}")
    return d


def main():
    d = opentender()
    d.drop(columns=["suppliers"]).to_parquet(DATA / "ot_records.parquet", index=False)


if __name__ == "__main__":
    main()
