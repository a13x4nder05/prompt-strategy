"""Step 4: does a signal family beat the placebo out of sample? Bootstrap check and summary tables.

For each arena, on the TEST cutoffs (models refitted on train + validation, seed 0 predictions from step 3):
  gain_add  = AP(base + family) - AP(base + placebo)   the family adds more than random identity columns
  gain_drop = AP(all) - AP(all - family)                the full model loses something without it
Both with a 90% interval from a cluster bootstrap over buyers (400 resamples: a buyer's rows at all test cutoffs
are drawn together). A family "beats placebo" when the lower end of gain_add's interval is above 0.
Also writes the top-ranked test candidates per arena with their names, so the list can be read by eye.

Writes results/family_vs_placebo.csv, results/headline.csv, results/<arena>/top_test_candidates.csv."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from common import RES, DATA, log

B = 400
rng = np.random.default_rng(0)


def boot(pr, cols):
    """AP and AUC per column on B cluster-bootstrap resamples of buyers."""
    buyers = pr.buyer.unique()
    idx = pr.groupby("buyer").indices
    out = {c: [] for c in cols}
    for _ in range(B):
        pick = rng.choice(len(buyers), len(buyers), replace=True)
        rows = np.concatenate([idx[buyers[i]] for i in pick])
        y = pr.y.values[rows]
        if y.sum() == 0:
            continue
        for c in cols:
            out[c].append(average_precision_score(y, pr[c].values[rows]))
    return {c: np.array(v) for c, v in out.items()}


def main():
    rows, head = [], []
    for arena in ("eu", "it", "fi"):
        f = RES / arena / "predictions_test.parquet"
        if not f.exists():
            log(f"{arena}: no predictions yet")
            continue
        pr = pd.read_parquet(f)
        sets = [c for c in pr.columns if c not in ("cutoff", "y", "buyer")]
        bs = boot(pr, sets)
        fams = sorted({c[5:] for c in sets if c.startswith("base+") and c != "base+placebo"})
        for fam in fams:
            add = bs[f"base+{fam}"] - bs["base+placebo"]
            r = dict(arena=arena, family=fam,
                     ap_base_plus=average_precision_score(pr.y, pr[f"base+{fam}"]),
                     ap_base_placebo=average_precision_score(pr.y, pr["base+placebo"]),
                     gain_add=float(np.mean(add)), gain_add_lo=float(np.quantile(add, 0.05)),
                     gain_add_hi=float(np.quantile(add, 0.95)))
            if f"all-{fam}" in bs:
                drop = bs["all"] - bs[f"all-{fam}"]
                r.update(gain_drop=float(np.mean(drop)), gain_drop_lo=float(np.quantile(drop, 0.05)),
                         gain_drop_hi=float(np.quantile(drop, 0.95)))
            r["beats_placebo"] = bool(r["gain_add_lo"] > 0)
            rows.append(r)
        for c in ("baseline", "base", "base+placebo", "all", "all+placebo"):
            if c in pr:
                a = bs[c]
                head.append(dict(arena=arena, set=c, ap=average_precision_score(pr.y, pr[c]),
                                 ap_lo=float(np.quantile(a, 0.05)), ap_hi=float(np.quantile(a, 0.95)),
                                 auc=roc_auc_score(pr.y, pr[c]), base_rate=float(pr.y.mean()),
                                 test_rows=len(pr), test_positives=int(pr.y.sum())))
        # top candidates at the last test cutoff, with names
        n = pd.read_parquet(DATA / f"notices_{arena}.parquet", columns=["buyer", "name"])
        names = n.groupby("buyer").name.agg(lambda s: s.mode().iat[0] if len(s.mode()) else s.iat[0])
        last = pr[pr.cutoff == pr.cutoff.max()].sort_values("all", ascending=False).head(50).copy()
        last["name"] = last.buyer.map(names)
        last[["cutoff", "buyer", "name", "all", "y"]].rename(columns={"all": "p_new_publisher_12m"}) \
            .to_csv(RES / arena / "top_test_candidates.csv", index=False)
        log(f"{arena}: top 50 at {pr.cutoff.max().date()}: {int(last.y.sum())} became new publishers "
            f"(base rate {pr[pr.cutoff == pr.cutoff.max()].y.mean():.3%})")
    fv = pd.DataFrame(rows)
    fv.to_csv(RES / "family_vs_placebo.csv", index=False)
    hd = pd.DataFrame(head)
    hd.to_csv(RES / "headline.csv", index=False)
    pd.set_option("display.width", 200)
    log(hd.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    log(fv.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
