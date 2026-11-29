"""Pull national (and below-threshold) health-building construction notices from OpenTender, all EU/EEA countries.

Reuses first_iteration/code/16_pull_opentender.py (same OCP registry copies, same slim() that drops every contact
point), but keeps construction instead of medtech:
  CPV 45215* (construction of health and social facilities), or
  any works CPV 45* whose title names a health building in the local language (many national portals only use the
  generic 45000000 code)
Countries with national records first (OpenTender is TED-only for DE, the Nordics, BE, LU, MT, CY, GR, LV).
Output: building_projects/data_raw/opentender_construction/<cc>_<year>.jsonl.gz (+ .done markers, resumable)
Usage: python sources/14_pull_opentender_construction.py [threads]
"""
import collections, gzip, importlib.util, json, pathlib, re, sys
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
CODE = HERE.parents[1] / "first_iteration" / "code"
spec = importlib.util.spec_from_file_location("ot", CODE / "16_pull_opentender.py"); ot = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(CODE)); spec.loader.exec_module(ot)
OUT = HERE.parent / "data_raw" / "opentender_construction"
TMP = OUT / "_tmp"
OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(exist_ok=True)
HEALTH = re.compile(r"(?i)hospital|hôpital|hopital|\bchu\b|centre hospitalier|ehpad|clinic|klinik|krankenhaus|spital|"
                    r"szpital|przychodni|zakład opiekuńcz|nemocnic|poliklinik|kórház|rendelőintézet|bolnic|bolnišn|dom zdravlja|"
                    r"zdravstven|ospedal|casa della salute|casa di comunit|rsa\b|residenza sanitaria|centro de salud|centro de saúde|"
                    r"centro sanitario|lar de idosos|residencia de mayores|ziekenhuis|zorgcentrum|verpleeghuis|sjukhus|vårdcentral|"
                    r"sykehus|sygehus|sairaala|terveysasema|terveyskeskus|haigla|ligonin|slimnīc|болниц|spitalul|centrul medical|"
                    r"cămin|nursing home|care home|health cent|maternit|psychiatr|pflegeheim|seniorenheim|altenheim")
ORDER = ["PL", "ES", "PT", "FR", "SK", "RO", "BG", "CZ", "AT", "CH", "HU", "HR", "IE", "SI", "LT", "EE", "NL", "IT",
         "LV", "DE", "SE", "BE", "FI", "NO", "GR", "DK", "LU", "MT", "CY", "IS"]


def keep(s):
    c = s["cpvs"]
    if any(x.startswith("45215") for x in c):
        return True
    return any(x.startswith("45") for x in c) and bool(HEALTH.search(s.get("title") or ""))


def pull(job):
    cc, year = job
    out, done = OUT / f"{cc}_{year}.jsonl.gz", OUT / f"{cc}_{year}.done"
    if done.exists():
        return cc, year, "skip", 0
    tmp = TMP / f"{cc}_{year}.jsonl.gz"
    if not ot.get(ot.REG.format(pid=ot.PUBS[cc], year=year), tmp):
        done.write_text("missing\n")
        return cc, year, "missing", 0
    n = collections.Counter()
    try:
        with gzip.open(tmp, "rt") as fh, gzip.open(out, "wt") as fo:
            for line in fh:
                s = ot.slim(json.loads(line))
                n["all"] += 1
                if keep(s):
                    n[s["source"]] += 1
                    fo.write(json.dumps(s, ensure_ascii=False) + "\n")
    except (EOFError, gzip.BadGzipFile, json.JSONDecodeError) as e:
        tmp.unlink(missing_ok=True); out.unlink(missing_ok=True)
        return cc, year, f"bad file ({e.__class__.__name__})", 0
    tmp.unlink(missing_ok=True)
    done.write_text(json.dumps(n) + "\n")
    return cc, year, "ok", sum(v for k, v in n.items() if k != "all")


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    jobs = [(cc, y) for cc in ORDER if cc in ot.PUBS for y in ot.YEARS]
    with ThreadPoolExecutor(threads) as ex:
        for cc, year, status, k in ex.map(pull, jobs):
            print(f"{cc} {year} {status} kept={k}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
