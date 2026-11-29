"""Shared helpers for the new-actor study: paths, name normalisation, the time split, the model and the metrics.

Paths: derived tables go to new_actors/data/ (git-ignored, rebuilt by the scripts); small results to
new_actors/results/. Raw pulls are read from the main checkout (read-only) when the worktree has no LFS copy."""
import json, pathlib, re, unicodedata, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
DATA = HERE / "data"
RES = HERE / "results"
DATA.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
MAIN = pathlib.Path("/root/prompt-strategy")


def raw_dir(sub):
    """data_raw/<sub> in this worktree if it holds real files, else the main checkout's copy."""
    for base in (REPO / "first_iteration" / "data_raw" / sub, MAIN / "first_iteration" / "data_raw" / sub):
        fs = sorted(base.glob("*.jsonl.gz")) + sorted(base.glob("*.jsonl"))
        if fs and fs[0].stat().st_size > 1000:   # an LFS pointer is ~130 bytes
            return base
    raise FileNotFoundError(sub)


def fi_data(name):
    return REPO / "first_iteration" / "data" / name


def log(*a):
    print(*a, flush=True)


# ---------------- names (as in first_iteration steps 7 and 9, with more legal forms) ----------------
def norm(s):
    if not isinstance(s, str):
        return None
    s = unicodedata.normalize("NFKD", s.replace("&quot;", '"').replace("&amp;", "&"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip() or None


LEGAL = re.compile(
    r"\b(sp z o o|spolka z ograniczona odpowiedzialnoscia|spolka akcyjna|sp k|sp j|s c|s r o|spol s r o|a s|"
    r"spa|s p a|srl|s r l|srls|unipersonale|gmbh|mbh|co kg|kg|ag|ab|oy|oyj|asa|as|aps|sa|s a|sas|s a s|sarl|"
    r"eurl|snc|bv|b v|nv|n v|vof|ltd|limited|llc|inc|plc|corp|corporation|co|company|kft|zrt|nyrt|bt|"
    r"d o o|doo|d d|dd|uab|sia|ou|as|ad|eood|ood|sl|s l|slu|s l u|lda|unipessoal|ltda|e k|ek|se|ike|epe|"
    r"s c a r l|scarl|soc coop|societa|cooperativa|in liquidazione)\b")


def norm_company(s):
    s = norm(s)
    if not s:
        return None
    s = LEGAL.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if s and len(s) >= 3 else None


def cpv_groups(codes):
    out = set()
    for c in codes if isinstance(codes, (list, tuple, np.ndarray)) else []:
        c = str(c).split("-")[0].strip()
        if c.startswith("331"):
            out.add(c[:4])
        elif c == "33000000":
            out.add("3300")
    return sorted(out)


DISTRIB = re.compile(r"\b(distribu\w*|trading|handel\w*|commerc\w*|comercial\w*|import\w*|export\w*|hurt\w*|"
                     r"vertrieb\w*|forniture|depot|supply|supplies|service\w*|servizi|group|holding)\b")


# ---------------- time split, model, metrics ----------------
def time_split(cutoffs, horizon_months, frac=(0.70, 0.15, 0.15)):
    """70/15/15 split of the ordered cutoffs into train / validation / test, then a purge: a train row is kept
    only if its target window closes before the first validation cutoff, a validation row only if its window
    closes before the first test cutoff (as step 8: every training window closes before the test starts).
    Returns dict name -> list of cutoffs, and the purged lists used for fitting."""
    cs = sorted(pd.to_datetime(pd.Series(cutoffs).unique()))
    n = len(cs)
    a, b = int(round(n * frac[0])), int(round(n * (frac[0] + frac[1])))
    tr, va, te = cs[:a], cs[a:b], cs[b:]
    h = pd.DateOffset(months=horizon_months)
    tr_fit = [c for c in tr if c + h <= va[0]]
    trva_fit = [c for c in tr + va if c + h <= te[0]]
    return dict(train=tr, val=va, test=te, train_fit=tr_fit, trainval_fit=trva_fit)


def model(seed=0, min_leaf=100, **kw):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=min_leaf,
                                          l2_regularization=1.0, categorical_features="from_dtype",
                                          random_state=seed, **kw)


def prec_at_k(y, s, k, w=None):
    """Precision in the top k rows. With sampling weights, k counts weighted rows (each kept negative stands
    for 1/rate negatives), so it estimates precision in the top k of the full population."""
    o = np.argsort(-s, kind="stable")
    y, w = np.asarray(y)[o], (np.ones(len(o)) if w is None else np.asarray(w)[o])
    cw = np.cumsum(w)
    m = cw <= k
    if not m.any():
        m[0] = True
    return float((y[m] * w[m]).sum() / w[m].sum())


def metrics(y, s, w=None, groups=None, k=(100, 1000)):
    y, s = np.asarray(y), np.asarray(s)
    out = dict(n=int(len(y)), pos=int(y.sum()),
               base_rate=float(np.average(y, weights=w)) if len(y) else np.nan)
    if y.min() == y.max():
        return out
    out["auc"] = float(roc_auc_score(y, s, sample_weight=w))
    out["ap"] = float(average_precision_score(y, s, sample_weight=w))
    for kk in k:
        if groups is None:
            out[f"p@{kk}"] = prec_at_k(y, s, kk, w)
        else:  # per cutoff, then averaged (as step 8: top K per quarter)
            g = pd.Series(groups).values
            vals = [prec_at_k(y[g == u], s[g == u], kk, None if w is None else np.asarray(w)[g == u])
                    for u in np.unique(g)]
            out[f"p@{kk}"] = float(np.mean(vals))
    return out


def add_placebos(df, key_supplier=None, key_market=None, n=3, seed=0):
    """Random columns, constant within an entity, so they carry identity but no signal."""
    rng = np.random.default_rng(seed)
    cols = []
    for name, key in (("pl_s", key_supplier), ("pl_m", key_market)):
        if key is None:
            continue
        u = df[key].unique()
        for i in range(n):
            c = f"{name}{i}"
            df[c] = df[key].map(dict(zip(u, rng.normal(size=len(u))))).astype("float32")
            cols.append(c)
    return cols


def run_suite(df, y, fams, base_cols, baseline, split, label, wcol=None, seeds=(0, 1, 2), extra_sets=None,
              k=(100, 1000), min_leaf=100):
    """Fit and score: baseline (a single ranking column, no model), base family, base + placebo,
    base + each family, all families, all minus each family (ablation). Reported on validation (model fitted on
    train_fit) and test (refitted on train+val, purged). Returns a long DataFrame of scores."""
    rows = []
    PL = fams.pop("placebo")
    sets = {"base": base_cols, "base+placebo": base_cols + PL}
    for f, cols in fams.items():
        sets[f"base+{f}"] = base_cols + cols
    allc = base_cols + [c for cols in fams.values() for c in cols]
    sets["all"] = allc
    sets["all+placebo"] = allc + PL
    for f, cols in fams.items():
        sets[f"all-{f}"] = [c for c in allc if c not in cols]
    if extra_sets:
        sets.update(extra_sets)
    fams["placebo"] = PL
    imp = None
    preds = {}
    for phase, fit_cuts, ev_cuts in (("val", split["train_fit"], split["val"]),
                                     ("test", split["trainval_fit"], split["test"])):
        tr = df[df.cutoff.isin(fit_cuts)]
        ev = df[df.cutoff.isin(ev_cuts)]
        w_tr = None if wcol is None else tr[wcol].values
        w_ev = None if wcol is None else ev[wcol].values
        r = metrics(ev[y].values, ev[baseline].values, w_ev, ev.cutoff.values, k)
        rows.append(dict(task=label, phase=phase, set="baseline:" + baseline, seed=-1, **r))
        for name, cols in sets.items():
            for sd in seeds:
                m = model(sd, min_leaf).fit(tr[cols], tr[y].values, sample_weight=w_tr)
                s = m.predict_proba(ev[cols])[:, 1]
                r = metrics(ev[y].values, s, w_ev, ev.cutoff.values, k)
                rows.append(dict(task=label, phase=phase, set=name, seed=sd, **r))
                if sd == seeds[0]:
                    preds[(phase, name)] = s.astype("float32")
                if phase == "test" and name == "all" and sd == 0:
                    imp = perm_importance(m, ev, cols, y, w_ev)
            log(f"  [{label}] {phase} {name:28s} auc={np.mean([x.get('auc', np.nan) for x in rows[-len(seeds):]]):.4f} "
                f"ap={np.mean([x.get('ap', np.nan) for x in rows[-len(seeds):]]):.4f}")
        pr = ev[["cutoff", y] + ([key] if (key := ("buyer" if "buyer" in ev else None)) else [])].copy()
        pr["baseline"] = ev[baseline].values
        for (ph, name), v in preds.items():
            if ph == phase:
                pr[name] = v
        pr.to_parquet(RES / label / f"predictions_{phase}.parquet", index=False)
    return pd.DataFrame(rows), imp


def perm_importance(m, ev, cols, y, w, n=40000, seed=0):
    """Drop in average precision when a column is shuffled (on up to n test rows, 2 repeats)."""
    rng = np.random.default_rng(seed)
    e = ev.sample(min(n, len(ev)), random_state=seed) if len(ev) > n else ev
    ww = None if w is None else pd.Series(w, index=ev.index).loc[e.index].values
    X = e[cols].copy()
    base = average_precision_score(e[y], m.predict_proba(X)[:, 1], sample_weight=ww)
    out = []
    for c in cols:
        d = []
        for _ in range(2):
            Xs = X.copy()
            Xs[c] = rng.permutation(Xs[c].values)
            d.append(base - average_precision_score(e[y], m.predict_proba(Xs)[:, 1], sample_weight=ww))
        out.append(dict(feature=c, ap_drop=float(np.mean(d))))
    return pd.DataFrame(out).sort_values("ap_drop", ascending=False)


def summarise(scores):
    """Mean over seeds, and the gain of each set over 'base' and over 'base+placebo' (and of all-minus-f
    against all), so a family 'beats placebo' if its gain over base exceeds the placebo's gain."""
    g = scores.groupby(["task", "phase", "set"], sort=False)[["auc", "ap", "p@100", "p@1000", "base_rate", "n", "pos"]]
    s = g.mean().reset_index()
    out = []
    for (t, ph), d in s.groupby(["task", "phase"], sort=False):
        d = d.copy()
        b = d.set_index("set")
        for m in ("auc", "ap"):
            d[f"{m}_vs_base"] = d[m] - b.loc["base", m]
            d[f"{m}_vs_placebo"] = d[m] - b.loc["base+placebo", m]
            d[f"{m}_vs_all"] = d[m] - b.loc["all", m]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def dump_json(obj, path):
    pathlib.Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
