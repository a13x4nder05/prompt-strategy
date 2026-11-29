"""Wider Italian project set: every CUP generated 2017+ whose owner buys medtech (any sector), plus all health
buildings (settore 05 / sottosettore 30). Output: data/opencup_wide.parquet
Usage: python 07a_opencup_wide.py"""
import csv, io, re, zipfile, importlib.util, pathlib
import collections
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s1", HERE / "01_italy_projects_to_contracts.py"); s1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s1)

def main():
    # owners that are real medtech buyers: at least 50 medtech contracts 2018+ (health authorities, hospitals)
    cnt = collections.Counter()
    for x in s1.read_jsonl(s1.NAT / "it_cig_*.jsonl"):
        b = re.sub(r"\D", "", str((x.get("buyer-identifier") or [""])[0]))[-11:]
        if b:
            cnt[b] += 1
    buyers = {b for b, n in cnt.items() if n >= 50}; s1.log("buyers with >=50 medtech contracts", len(buyers))
    rows, seen, kept, writer = [], 0, 0, None
    out = s1.DATA / "opencup_wide.parquet"
    csv.field_size_limit(50_000_000)
    with zipfile.ZipFile(s1.RAW / "OpendataComplessivo.zip") as z:
        for n in [m for m in z.namelist() if m.lower().endswith(".csv")]:
            with z.open(n) as fh:
                head = fh.read(4096).decode("utf-8", "replace")
            delim = ";" if head.count(";") >= head.count(",") else ","
            with z.open(n) as fh:
                for x in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace"), delimiter=delim):
                    seen += 1
                    owner = re.sub(r"\D", "", x.get("PIVA_CODFISCALE_SOG_TITOLARE") or "")[-11:]
                    sett, sub = (x.get("CODICE_SETTORE_INTERVENTO") or "").zfill(2), (x.get("CODICE_SOTTOSETTORE_INTERVENTO") or "").zfill(2)
                    hb = sett == "05" and sub == "30"
                    yr = (x.get("DATA_GENERAZIONE_CUP") or "")[-4:]
                    nat = (x.get("CODICE_NATURA_INTERVENTO") or "").zfill(2)
                    if hb or (owner in buyers and yr >= "2018" and nat in ("01", "03")):
                        r = {k: x.get(k) for k in s1.KEEP}
                        r["owner_id"], r["kind"] = owner, "health_building" if hb else f"buyer_{sett}_{sub}"
                        rows.append(r)
                    if len(rows) >= 200_000:
                        t = pa.Table.from_pylist(rows); writer = writer or pq.ParquetWriter(out, t.schema)
                        writer.write_table(t.cast(writer.schema)); kept += len(rows); rows = []
                    if seen % 5_000_000 == 0:
                        s1.log(f"scanned {seen:,} kept {kept + len(rows):,}")
    if rows:
        t = pa.Table.from_pylist(rows); writer = writer or pq.ParquetWriter(out, t.schema); writer.write_table(t.cast(writer.schema))
    writer.close()
    d = pd.read_parquet(out).drop_duplicates("CUP")
    d["ANNO_DECISIONE"] = pd.to_numeric(d.ANNO_DECISIONE, errors="coerce")
    d["COSTO_PROGETTO"] = pd.to_numeric(d.COSTO_PROGETTO.astype(str).str.replace(",", "."), errors="coerce")
    d.to_parquet(out, index=False)
    s1.log("kept", len(d), d.kind.value_counts().head(8).to_dict())

if __name__ == "__main__":
    main()
