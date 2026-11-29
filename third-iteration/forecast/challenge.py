"""Check the TED-trained forecaster against the Viran challenge sample (training-data/raw/notices.parquet).

The sample mixes TED with 90 national portals, so it records calls the TED history never sees. For each
test cutoff of a trained model, Viran medtech competition notices in months m..m+H-1 are matched to pairs by
country + normalised buyer name + 4-digit CPV group (the TED panel's buyer key). Scored rows are the TED
pairs of buyers that appear in the sample. Reports AUC / AP for the model and the frequency baseline, split
into all sample calls and calls from national portals only.
"""
import json
import pathlib
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "third-iteration" / "data"
MODELS = ROOT / "third-iteration" / "models"
SAMPLE = ROOT / "training-data" / "raw" / "notices.parquet"
M0 = pd.Period("2016-11", "M")
ISO_FIX = {"GR": "EL", "UK": "GB"}


def norm(s):
    if not isinstance(s, str):
        return None
    s = unicodedata.normalize("NFKD", s.replace("&quot;", '"').replace("&amp;", "&"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip() or None


def sample_calls():
    n = pd.read_parquet(SAMPLE, columns=["notice_type", "published_at", "source", "country", "buyer_name",
                                         "cpv_codes", "lots", "notice_ref", "title"])
    n = n[n.notice_type == "competition"].copy()

    def groups(r):
        codes = list(r.cpv_codes if r.cpv_codes is not None else [])
        for lot in (r.lots if r.lots is not None else []):
            lc = lot.get("cpv_codes")
            codes += list(lc) if lc is not None else []
        return sorted({"3300" if c[:8] == "33000000" else c[:4] for c in codes if isinstance(c, str)
                       and (c.startswith("331") or c[:8] == "33000000")})
    n["groups"] = n.apply(groups, axis=1)
    n = n[n.groups.str.len() > 0].explode("groups")
    n["country"] = n.country.replace(ISO_FIX)
    n["buyer"] = n.country.fillna("XX") + "|" + n.buyer_name.apply(norm).fillna("")
    n["pub"] = n.published_at.dt.tz_convert(None)
    n["mm"] = (n.pub.dt.year - M0.year) * 12 + n.pub.dt.month - M0.month
    return n


def check(name, horizons=(1, 3, 6)):
    pred = pd.read_parquet(MODELS / name / "test_predictions.parquet")
    pairs = pd.read_parquet(DATA / "pairs.parquet")
    pred = pred.merge(pairs[["pid", "buyer", "cpv4"]], on="pid")
    ch = sample_calls()
    first_sample = int(ch.mm.min())
    last_sample = int(ch.mm.max())
    buyers = set(ch.buyer)
    pred = pred[pred.buyer.isin(buyers)]
    cum = np.cumsum(pred[[f"p{i}" for i in range(12)]].to_numpy(), 1)
    res = {"sample_medtech_calls": int(ch.notice_ref.nunique()), "sample_buyers_in_ted_panel": int(pred.buyer.nunique())}
    for h in horizons:
        rows = []
        for m, g in pred.groupby("m"):
            if m + h - 1 > last_sample - 1 or m < first_sample + 3:   # sample month must be complete and covered
                continue
            w = ch[(ch.mm >= m) & (ch.mm < m + h)]
            g = g.assign(p=cum[pred.m.to_numpy() == m, h - 1],
                         y=(g.buyer + "#" + g.cpv4).isin(set(w.buyer + "#" + w.groups)),
                         y_nat=(g.buyer + "#" + g.cpv4).isin(set(w[w.source != "ted"].buyer + "#" + w[w.source != "ted"].groups)),
                         y_ted_truth=(g.first_k >= 0) & (g.first_k < h))
            known = (w.buyer + "#" + w.groups).drop_duplicates().isin(set(g.buyer + "#" + g.cpv4)).mean()
            rows.append(g.assign(known_share=known))
        if not rows:
            continue
        d = pd.concat(rows)
        d["freq"] = d.calls_12m + 0.01 * d.call_all.clip(upper=99)
        r = {"cutoffs": sorted({str(M0 + int(m)) for m in d.m}), "rows": len(d), "positives": int(d.y.sum()),
             "share_of_sample_calls_from_known_pairs": float(d.groupby("m").known_share.first().mean())}
        for lab in ("y", "y_nat"):
            if d[lab].nunique() == 2:
                r[lab] = {"auc_model": roc_auc_score(d[lab], d.p), "auc_freq": roc_auc_score(d[lab], d.freq),
                          "ap_model": average_precision_score(d[lab], d.p),
                          "ap_freq": average_precision_score(d[lab], d.freq), "base_rate": float(d[lab].mean())}
        r["auc_ceiling_ted_truth"] = float(roc_auc_score(d.y, d.y_ted_truth)) if d.y.nunique() == 2 else None
        res[f"H{h}"] = r
    json.dump(res, open(MODELS / name / "challenge_check.json", "w"), indent=1, default=str)
    return res


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1] if len(sys.argv) > 1 else "late"), indent=1, default=str))
