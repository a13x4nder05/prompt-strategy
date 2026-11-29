"""Buyer matching across name variants, sources and reforms: one cluster id per real buyer.

Nodes are buyer keys as the chain model uses them: ISO2 country + normalised name. Edges, from exact to fuzzy:
  ot_id     names that OpenTender (DIGIWHIST entity resolution) gives the same buyer id
  ted_link  a TED notice and its OpenTender copy (OpenTender keeps the TED id, e.g. "2020/S 247-610742"), so the
            TED name joins that OpenTender buyer
  canon     same name after removing legal forms, generic words and department suffixes ("- Dział Zamówień")
  fuzzy     character 3-4-gram TF-IDF cosine >= 0.92 between canonical names in the same country
  reform    Finland's 2023 wellbeing-county reform (region map of 12_finland_wide.py), Sweden's landsting -> region
Sources: TED medtech (first_iteration/data_raw/ted_buyer), TED construction (ted_inst), OpenTender medtech
(first_iteration/data_raw/opentender) and OpenTender construction (data_raw/opentender_construction, if pulled).
Output: building_projects/data/buyer_alias.parquet (key, cluster, n_names), results/buyer_alias_report.json,
results/buyer_alias_samples.csv (merges to eyeball)
Usage: python sources/15_buyer_aliases.py
"""
import collections, glob, gzip, importlib.util, json, pathlib, re, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

HERE = pathlib.Path(__file__).resolve().parent
BP = HERE.parent
spec = importlib.util.spec_from_file_location("eu", HERE / "11_eu_chain.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
spec2 = importlib.util.spec_from_file_location("fiw", HERE / "12_finland_wide.py"); fiw = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(fiw)
norm, first, read_jsonl = eu.norm_name, eu.first, eu.read_jsonl
ISO2 = {"AUT": "AT", "BEL": "BE", "BGR": "BG", "HRV": "HR", "CYP": "CY", "CZE": "CZ", "DNK": "DK", "EST": "EE", "FIN": "FI",
        "FRA": "FR", "DEU": "DE", "GRC": "GR", "HUN": "HU", "ISL": "IS", "IRL": "IE", "ITA": "IT", "LVA": "LV", "LTU": "LT",
        "LUX": "LU", "MLT": "MT", "NLD": "NL", "NOR": "NO", "POL": "PL", "PRT": "PT", "ROU": "RO", "SVK": "SK", "SVN": "SI",
        "ESP": "ES", "SWE": "SE", "CHE": "CH", "GBR": "GB", "LIE": "LI", "MNE": "ME", "SRB": "RS", "MKD": "MK"}
LEGAL = set("""gmbh ggmbh mbh ag kg eg ev e v aor kdor kdoer sa sas sasu sarl spa srl s r l s p a sp z o o spzoz zoz sp k s a as a s
oy oyj ab hf ltd limited plc bv b v nv n v vzw asbl kft zrt nonprofit d o o doo d d sro s r o spol o p s z s p o ops
ug inc corp company co the de del della dei la le les der die das und et y e i of and du des van het een""".split())
GENERIC = set("""abteilung einkauf beschaffung zentraleinkauf vergabestelle service servizio ufficio dipartimento direzione
department procurement purchasing dzial zamowien publicznych sekcja zakupow achats direction service des marches
hankinta hankintapalvelut inkop upphandling enheten afdeling indkob""".split())
SPLIT = re.compile(r"\s+[-–/|]\s+|\s*\(|,\s+")


def canon(raw):
    if not isinstance(raw, str):
        return None
    head = SPLIT.split(raw)[0]
    base = head if len(head.split()) >= 2 else raw
    toks = [t for t in (norm(base) or "").split() if t not in LEGAL and t not in GENERIC]
    return " ".join(toks) or None


def ted_pub_from_ot(tid):
    m = re.match(r"^(\d{4})/S \d+-0*(\d+)", tid or "")
    return f"{m.group(2)}-{m.group(1)}" if m else None


class UF:
    def __init__(self):
        self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra
        return ra != rb


def main():
    names = collections.Counter()          # key -> notices
    raw_of = {}                            # key -> one raw name
    ted_pub_key = {}
    for kind, path in (("med", eu.RAW / "ted_buyer" / "ted_med_*.jsonl"), ("inst", eu.RAW / "ted_inst" / "ted_inst_*.jsonl")):
        for x in read_jsonl(path):
            raw, c = first(x.get("buyer-name")), ISO2.get(first(x.get("buyer-country")) or "")
            k = f"{c}|{norm(raw)}" if c and norm(raw) else None
            if not k:
                continue
            names[k] += 1; raw_of.setdefault(k, raw)
            if x.get("publication-number"):
                ted_pub_key[str(x["publication-number"]).lstrip("0")] = k
    print("TED buyer keys", len(names), flush=True)
    uf = UF(); edges = collections.Counter(); samples = []

    per_edge = collections.Counter()

    def grams(t):
        t = canon(t) or norm(t) or ""
        return {t[i:i + 3] for i in range(max(len(t) - 2, 1))}

    def similar(a, b, thr):
        ga, gb = grams(raw_of.get(a, a.split("|", 1)[-1])), grams(raw_of.get(b, b.split("|", 1)[-1]))
        return len(ga & gb) / max(1, len(ga | gb)) >= thr

    def link(a, b, why):
        # links from OpenTender ids / TED copies must also look alike (OpenTender sometimes stores a title as the name)
        if why in ("ot_id", "ted_link") and not similar(a, b, 0.3):
            edges[why + "_rejected"] += 1
            return
        if a != b and uf.union(a, b):
            edges[why] += 1
            per_edge[why] += 1
            if per_edge[why] <= 600:
                samples.append((why, raw_of.get(a, a), raw_of.get(b, b)))

    ot_files = sorted(glob.glob(str(eu.RAW / "opentender" / "*_*.jsonl.gz"))) + \
        sorted(glob.glob(str(BP / "data_raw" / "opentender_construction" / "*_*.jsonl.gz")))
    ot_first = {}
    for f in ot_files:
        cc = pathlib.Path(f).name.split("_")[0]
        try:
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    x = json.loads(line)
                    bid, raw = x.get("buyer_id"), x.get("buyer_name")
                    if not bid or not norm(raw):
                        continue
                    k = f"{cc}|{norm(raw)}"
                    names[k] += 1; raw_of.setdefault(k, raw)
                    node = f"OT:{bid}"
                    if node in ot_first:
                        link(ot_first[node], k, "ot_id")
                    else:
                        ot_first[node] = k; uf.find(k)
                    p = ted_pub_from_ot(x.get("tender_id"))
                    if p and p in ted_pub_key:
                        link(k, ted_pub_key[p], "ted_link")
        except (EOFError, OSError):
            continue
    print("after OpenTender", dict(edges), flush=True)

    keys = list(names)
    for k in keys:
        uf.find(k)
    by_canon = {}
    for k in keys:
        c = k.split("|", 1)[0]
        cn = canon(raw_of.get(k))
        if cn:
            ck = f"{c}|{cn}"
            if ck in by_canon:
                link(by_canon[ck], k, "canon")
            else:
                by_canon[ck] = k
    # fuzzy within country on canonical names
    for c in sorted({k.split("|", 1)[0] for k in keys}):
        ks = [k for k in keys if k.startswith(c + "|")]
        cs = [canon(raw_of.get(k)) or k.split("|", 1)[1] for k in ks]
        if len(ks) < 2:
            continue
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1, sublinear_tf=True).fit_transform(cs)
        nn = NearestNeighbors(n_neighbors=min(4, len(ks)), metric="cosine", algorithm="brute").fit(X)
        for lo in range(0, len(ks), 4000):
            d, ix = nn.kneighbors(X[lo:lo + 4000])
            for i in range(d.shape[0]):
                for dist, j in zip(d[i][1:], ix[i][1:]):
                    a, b = lo + i, j
                    if 1 - dist >= 0.92 and len(cs[a]) >= 8 and len(cs[b]) >= 8:
                        # same digits (district numbers etc.) required on both sides
                        if re.findall(r"\d+", cs[a]) == re.findall(r"\d+", cs[b]):
                            link(ks[a], ks[b], "fuzzy")
    # reforms
    for k in keys:
        c, n = k.split("|", 1)
        if c == "FI" and fiw.HEALTH_BUYER.search(raw_of.get(k, n) or ""):
            rg = fiw.region(raw_of.get(k, n))
            if rg:
                link(f"FI|region {rg}", k, "reform")
        if c == "SE":
            m = re.search(r"(?:landstinget|region|landsting)\s+([a-zåäö]+)|([a-zåäö]+)\s+lans\s+landsting", n)
            if m:
                link(f"SE|region {m.group(1) or m.group(2)}", k, "reform")
    print("edges", dict(edges), flush=True)

    # cluster id = most frequent key of the cluster
    clusters = collections.defaultdict(list)
    for k in names:
        clusters[uf.find(k)].append(k)
    rep = {}
    for root, ks in clusters.items():
        r = max(ks, key=lambda k: names[k])
        for k in ks:
            rep[k] = r
    al = pd.DataFrame({"key": list(rep), "cluster": [rep[k] for k in rep]})
    al["n_names"] = al.groupby("cluster").key.transform("size")
    big = al.drop_duplicates("cluster").nlargest(8, "n_names")
    print("largest clusters", big[["cluster", "n_names"]].values.tolist(), flush=True)
    (BP / "data").mkdir(exist_ok=True)
    al.to_parquet(BP / "data" / "buyer_alias.parquet", index=False)

    # effect on the chain model's matching: TED construction buyers that are medtech buyers
    med_keys = set()
    for x in read_jsonl(eu.RAW / "ted_buyer" / "ted_med_*.jsonl"):
        if str(x.get("notice-type", "")).startswith("cn"):
            raw, c = first(x.get("buyer-name")), ISO2.get(first(x.get("buyer-country")) or "")
            if c and norm(raw):
                med_keys.add(f"{c}|{norm(raw)}")
    p = eu.projects()
    p["key"] = p.country.map(ISO2) + "|" + p.owner.str.split("|", n=1).str[1]
    med_cl = {rep.get(k, k) for k in med_keys}
    p["before"] = p.key.isin(med_keys)
    p["after"] = p.key.map(lambda k: rep.get(k, k)).isin(med_cl)
    by = p.groupby("country")[["before", "after"]].mean().round(3)
    by["projects"] = p.country.value_counts()
    rep_json = {"keys": len(rep), "clusters": int(al.cluster.nunique()), "edges": dict(edges),
                "match_before": round(float(p.before.mean()), 3), "match_after": round(float(p.after.mean()), 3),
                "by_country": by.sort_values("projects", ascending=False).reset_index().to_dict("records")}
    (BP / "results" / "buyer_alias_report.json").write_text(json.dumps(rep_json, indent=1, ensure_ascii=False, default=str))
    pd.DataFrame(samples, columns=["edge", "name_a", "name_b"]).to_csv(BP / "results" / "buyer_alias_samples.csv", index=False)
    print(json.dumps({k: v for k, v in rep_json.items() if k != "by_country"}, indent=1))
    print(by.sort_values("projects", ascending=False).head(20).to_string())


if __name__ == "__main__":
    main()
