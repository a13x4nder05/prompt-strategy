"""Re-score an already trained model on the current panel without retraining.

Used after the TED input was corrected (eForms versions no longer counted as calls): the frozen model from
models/<name> predicts the test cutoffs of its split from the rebuilt panel, and the labels come from the
corrected data. Country ids are remapped to the codes the model was trained with (pass the old notices
file). Writes models/<name>-rescored/ (model.txt copy + test_predictions.parquet) for evaluate.py etc.
"""
import argparse
import os
import pathlib
import shutil

import lightgbm as lgb
import numpy as np
import pandas as pd

from train import DATA, MODELS, SPLITS, months

PANEL = os.environ.get("PANEL", "panel")


def main(name, old_notices):
    src, dst = MODELS / name, MODELS / f"{name}-rescored"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "model.txt", dst / "model.txt")
    b = lgb.Booster(model_file=str(src / "model.txt"))
    cols = b.feature_name()
    old = sorted(pd.read_parquet(old_notices, columns=["buyer"]).buyer.str.split("|").str[0].unique())
    pairs = pd.read_parquet(DATA / "pairs.parquet")
    new = sorted(pairs.country.unique())
    remap = np.array([old.index(c) if c in old else -1 for c in new], dtype=np.float32)
    split = name.split("-")[0].split("_")[0]
    out = []
    for mo in months(*SPLITS[split]["test"]):
        x = pd.read_parquet(DATA / PANEL / f"m={mo}.parquet")
        x["country_id"] = remap[x.country_id.astype(int).to_numpy()]
        p = b.predict(x[cols], num_threads=20)
        r = x[["pid", "m", "first_k", "follow", "call_L1", "since_call", "call_all"]].copy()
        r["calls_12m"] = x[[f"call_L{k}" for k in range(1, 13)]].sum(axis=1)
        for k in range(13):
            r[f"p{k}"] = p[:, k].astype(np.float32)
        out.append(r)
    pd.concat(out, ignore_index=True).to_parquet(dst / "test_predictions.parquet", index=False)
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--old-notices", required=True)
    a = ap.parse_args()
    print(main(a.name, a.old_notices))
