"""Step 17: pull EUDAMED actors (manufacturers, authorised representatives, importers, notified bodies).

Why: signal B "MDR / IVDR: supplier withdraws a legacy device" (whiteboard step 2). The supplier side of
that signal needs to know which tender winners are registered medical device makers under MDR / IVDR, in
which country, and whether their registration is still active. The actor list gives each one an SRN
(e.g. DE-MF-000006413) and a status, and joins to TED and OpenTender award winners (step 9 incumbents) by
name or VAT number.

Source: the official Public EUDAMED API on the DG SANTE data platform (no key, JSON, 1,000 records a page
with a nextLink), https://api.datalake.sante.service.ec.europa.eu/eudamed/actors?api-version=v1.0&format=json
What is NOT here: certificates (issued, suspended, withdrawn) and devices. The official API only has actors
and reference lists (checked Nov 2026). The public search site has a certificates endpoint, but it answers
automated clients with 429 and asks them to use the official API instead, so this project does not scrape
it. Certificates would need a manual export from the EUDAMED site or a later version of the official API.
Kept: SRN, name, abbreviated name, actor type, status and its date, VAT number, country and town.
Never kept: e-mail, telephone, website, street address and the named person responsible for regulatory
compliance (PRRC) — personal or contact data the project does not need.
Output: data_raw/eudamed/actors_pXXXX.jsonl (pages, contact fields removed) and data/eudamed_actors.parquet
Usage: python 17_pull_eudamed_actors.py"""
import json, pathlib, time, requests
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data_raw" / "eudamed"
OUT.mkdir(parents=True, exist_ok=True)
START = "https://api.datalake.sante.service.ec.europa.eu/eudamed/actors?api-version=v1.0&format=json"
KEEP = ["ACTOR_ID", "NAME", "ABBREVIATED_NAME", "ACTOR_TYPE", "STATUS", "STATUS_FROM_DATE", "VERSION",
        "EUROPEAN_VAT_NUMBER", "ACT_COUNTRY_ISO2_CODE", "ACT_COUNTRY_TYPE", "ACT_ADDR_CITY_NAME"]


def get(url):
    for attempt in range(8):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200:
                return r.json()
            try:
                wait = float(r.headers.get("Retry-After", 0))
            except ValueError:
                wait = 0
            time.sleep(max(wait, 15 * (attempt + 1)))
        except requests.RequestException:
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def main():
    url, n, rows = START, 0, []
    while url:
        f = OUT / f"actors_p{n:04d}.jsonl"
        if f.exists() and (OUT / f"actors_p{n:04d}.next").exists():   # resume
            page = [json.loads(l) for l in open(f)]
            url = (OUT / f"actors_p{n:04d}.next").read_text().strip() or None
        else:
            d = get(url)
            page = [{k: x.get(k) for k in KEEP} for x in d.get("value", [])]
            with open(f, "w") as fh:
                for x in page:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            url = d.get("nextLink")
            (OUT / f"actors_p{n:04d}.next").write_text(url or "")
            time.sleep(1.0)
        rows += page
        n += 1
        if n % 10 == 0:
            print(f"page {n}: {len(rows):,} actors", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("ACTOR_ID")
    df.columns = ["srn", "name", "abbreviated_name", "actor_type", "status", "status_from", "version",
                  "vat", "country", "country_type", "city"]
    df["status_from"] = pd.to_datetime(df.status_from, errors="coerce")
    df.to_parquet(ROOT / "data" / "eudamed_actors.parquet", index=False)
    print(f"{len(df):,} actors")
    print(df.groupby(["actor_type", "status"]).size().unstack(fill_value=0).to_string())
    print(df[df.actor_type == "Manufacturer"].country.value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
