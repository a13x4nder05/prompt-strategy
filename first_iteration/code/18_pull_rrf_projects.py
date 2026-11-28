"""Step 18: pull health projects funded by the Recovery and Resilience Facility (RRF).

Why: signal B "EU funding with deadlines" (whiteboard step 2; research doc signal 5). National recovery
plans pay for hospital equipment programmes (Italy M6C2 I1.1, EUR 2.6 bn for 3,133 large devices; Spain
INVEAT, EUR 796 m) and the RRF must be finished by 31 Aug 2026, which bunched tenders in 2023-26 and leaves
a gap after. The project pages name the country, the measure (e.g. M6C2), the EU contribution and often
the hospital or region, so funded buyers that have not tendered yet can be flagged.

Source: the Commission's project showcase, https://reforms-investments.ec.europa.eu/projects_en (about
5,000 RRF and TSI projects, 10 per list page). There is no bulk download (the RRF scoreboard is a Qlik app),
so the script walks the list pages, keeps projects whose title or summary mentions health, then opens
each kept page. The output marks the ones about health care itself (care) and whether the amount shown is
the project's or the whole measure's (amount_level). It waits 5 s between requests; the site answers 429
to header-less clients and after about 100 quick requests (it then sends Retry-After: 0.000, so the script
backs off a minute or more). About 3 hours.
Output: data_raw/rrf/project_list.jsonl, data_raw/rrf/health_projects.jsonl, data/rrf_health_projects.parquet
Usage: python 18_pull_rrf_projects.py"""
import html, json, pathlib, re, time, requests
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data_raw" / "rrf"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://reforms-investments.ec.europa.eu"
HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/130 Safari/537.36", "Accept": "text/html", "Accept-Language": "en"}
# health care in English plus the words that turn up in translated titles (hospital, clinic, health).
HEALTH = re.compile(r"hospital|health|medic|clinic|diagnos|imaging|radiolog|radiother|oncolog|cancer|patient|"
                    r"nursing|care home|long-term care|telemedic|ambulan|emergency (?:care|department|service)|"
                    r"mammogra|tomograph|\bmri\b|linac|\bm6c|ospedal|sanit|szpital|zdrow|bolnic|nemocnic|krankenh|"
                    r"hôpital|hopital|santé|sairaal|sjukhus|sygehus|kórház|spital|hospitais|saúde", re.I)
# HEALTH is wide on purpose (it picks which pages to open). CARE then keeps projects about health care itself:
# "health" alone also matches "the health of their inhabitants" (trams, sewers) and "harmful to health" (roofs).
CARE = re.compile(r"hospital|health ?care|health (?:cent|unit|facilit|service|system|personnel|worker|professional|"
                  r"insurance|infrastructure|extension)|primary care|mental health|ministry of health|patient|clinic|"
                  r"diagnos|cancer|oncolog|radiolog|radiother|imaging|mammogra|tomograph|\bmri\b|surg|nursing|"
                  r"long-term care|telemedic|tele-?consult|ambulan|emergency (?:medical|physician|care|department)|"
                  r"medical (?:equipment|device|centre|center|care)|house of the community|community (?:health )?houses?|"
                  r"dental|\bm6c|ospedal|szpital|krankenh|nemocnic|bolnic|kórház|hospitais|saúde|\bsns\b", re.I)
S = requests.Session()
S.headers.update(HDR)


def fetch(url, tries=14):
    for attempt in range(tries):
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return None
            try:   # the site sends Retry-After as "0.000" at times: wait at least 30 s anyway
                wait = float(r.headers.get("Retry-After", 0))
            except ValueError:
                wait = 0
            time.sleep(max(wait, 60 * (attempt + 1)))
        except requests.RequestException:
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def text(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def parse_list(page):
    out = []
    for art in re.findall(r'<article[^>]*ecl-content-item[^>]*>.*?</article>', page, flags=re.S):
        m = re.search(r'href="(/projects/[^"]+)"[^>]*>(.*?)</a>', art, flags=re.S)
        if not m:
            continue
        d = re.search(r'ecl-content-block__description">(.*?)</div>', art, flags=re.S)
        loc = re.findall(r'<dd class="ecl-description-list__definition">(.*?)</dd>', art, flags=re.S)
        out.append({"url": BASE + m.group(1), "title": text(m.group(2)), "summary": text(d.group(1) if d else ""),
                    "locations": text(loc[0]) if loc else None})
    return out


def parse_project(page):
    body = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    fields = {text(a): text(b) for a, b in re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", body, flags=re.S)}
    # The description is the page text between the breadcrumb ("Home Projects <title> <title>") and the
    # field list ("Reference", "Project locations", ...).
    full = text(body)
    i = full.find("Home Projects ")
    j = min([k for k in (full.find(" Reference ", i), full.find(" Project locations ", i)) if k > 0] or [len(full)])
    desc = full[i + len("Home Projects "):j] if i >= 0 else ""
    return fields, desc[:4000]


def eur(s):
    m = re.search(r"€\s*([\d\s.,]+)", s or "")
    if not m:
        return None
    v = re.sub(r"[\s.,](?=\d{3}\b)", "", m.group(1).strip()).replace(",", ".")
    try:
        return float(v)
    except ValueError:
        return None


def main():
    lst_file, pages_file = OUT / "project_list.jsonl", OUT / "list_pages.jsonl"
    if lst_file.exists():
        projects = [json.loads(l) for l in open(lst_file)]
    else:   # resumable: each list page is saved as it comes in
        seen = {json.loads(l)["page"]: json.loads(l)["items"] for l in open(pages_file)} if pages_file.exists() else {}
        first = fetch(f"{BASE}/projects_en")
        last = max(int(x) for x in re.findall(r"\?page=(\d+)", first))
        seen[0] = parse_list(first)
        with open(pages_file, "a") as fh:
            for p in range(1, last + 1):
                if p in seen:
                    continue
                seen[p] = parse_list(fetch(f"{BASE}/projects_en?page={p}"))
                fh.write(json.dumps({"page": p, "items": seen[p]}, ensure_ascii=False) + "\n")
                fh.flush()
                if p % 50 == 0:
                    print(f"list page {p}/{last}", flush=True)
                time.sleep(5.0)
        projects = [x for p in sorted(seen) for x in seen[p]]
        with open(lst_file, "w") as fh:
            for x in projects:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    health = [p for p in {p["url"]: p for p in projects}.values() if HEALTH.search(p["title"] + " " + p["summary"])]
    print(f"{len(projects)} projects listed, {len(health)} about health care", flush=True)

    done_file = OUT / "health_projects.jsonl"
    done = {json.loads(l)["url"]: json.loads(l) for l in open(done_file)} if done_file.exists() else {}
    with open(done_file, "a") as fh:
        for i, p in enumerate(health):
            if p["url"] in done:
                continue
            page = fetch(p["url"])
            fields, desc = parse_project(page) if page else ({}, "")
            rec = {**p, "fields": fields, "description": desc}
            done[p["url"]] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            time.sleep(5.0)
            if i % 50 == 0:
                print(f"project {i}/{len(health)}", flush=True)
    rows = []
    for r in done.values():
        f = r["fields"]
        rows.append({"url": r["url"], "title": r["title"], "country": f.get("Project locations") or r["locations"],
                     "measure": f.get("Reference"), "eu_contribution_eur": eur(f.get("EU contribution")),
                     "website": f.get("Project website"), "summary": r["summary"],
                     "description": r["description"]})
    df = pd.DataFrame(rows)
    df["care"] = [bool(CARE.search(t + " " + s)) for t, s in zip(df.title, df.summary)]
    # Many pages show the whole measure's budget (e.g. EUR 8.9 bn on every Polish B3.4.1 project), not the
    # project's. An amount shared by two or more projects in the same country is taken as a measure total.
    shared = df.groupby(["country", "eu_contribution_eur"]).url.transform("size") > 1
    df["amount_level"] = np.where(df.eu_contribution_eur.isna(), None, np.where(shared, "measure", "project"))
    df.to_parquet(ROOT / "data" / "rrf_health_projects.parquet", index=False)
    print(df.country.value_counts().head(20).to_string())
    c = df[df.care]
    print(f"{len(c)} of {len(df)} about health care; EU contribution at project level, EUR bn:",
          round(c.loc[c.amount_level.eq("project"), "eu_contribution_eur"].sum() / 1e9, 2))


if __name__ == "__main__":
    main()
