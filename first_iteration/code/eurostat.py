"""Tiny Eurostat dissemination API client (JSON-stat 2.0 -> long DataFrame)."""
import itertools, requests, pandas as pd, pathlib, json
BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
RAW = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "eurostat"; RAW.mkdir(parents=True, exist_ok=True)

def get(code, **filters):
    params = [("format", "JSON"), ("lang", "EN")]
    for k, v in filters.items():
        for x in (v if isinstance(v, (list, tuple)) else [v]): params.append((k, x))
    tag = code + "_" + "_".join(f"{k}-{'+'.join(map(str, v if isinstance(v,(list,tuple)) else [v]))}" for k, v in filters.items())
    f = RAW / (tag[:150] + ".json")
    if f.exists(): d = json.loads(f.read_text())
    else:
        r = requests.get(BASE + code, params=params, timeout=300); r.raise_for_status(); d = r.json()
        f.write_text(json.dumps(d))
    ids, size = d["id"], d["size"]
    cats = [sorted(d["dimension"][i]["category"]["index"].items(), key=lambda kv: kv[1]) for i in ids]
    cats = [[k for k, _ in c] for c in cats]
    vals = d["value"]; rows = []
    # strides
    strides = [1] * len(size)
    for i in range(len(size) - 2, -1, -1): strides[i] = strides[i + 1] * size[i + 1]
    for key, v in vals.items():
        k = int(key); idx = []
        for s in strides: idx.append(k // s); k %= s
        rows.append([cats[j][idx[j]] for j in range(len(ids))] + [v])
    return pd.DataFrame(rows, columns=ids + ["value"])
