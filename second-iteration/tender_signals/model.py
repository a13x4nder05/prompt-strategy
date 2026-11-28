"""Chronological history baseline and shared nested multiple-instance scorer."""

from dataclasses import dataclass

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, string_hash, write_json
from .encoding import Retrieval, advance_cue


@dataclass
class History:
    estimator: object
    columns: int
    fallback: float

    def predict(self, design):
        shape = design.shape[:-1]
        columns = design.shape[-1]
        x = design.reshape(-1, columns)[:, :self.columns]
        values = self.estimator.predict_proba(x)[:, 1] if self.estimator else np.full(len(x), self.fallback)
        return np.clip(values.reshape(shape), 1e-5, 1 - 1e-5)


def fit_history(design, targets, columns):
    x = design.reshape(-1, design.shape[-1])[:, :columns]
    y = targets.ravel()
    fallback = (int(np.sum(y)) + 0.5) / (len(y) + 1)
    if y.size == 0 or np.all(y == y[0]):
        return History(None, columns, fallback)
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=150))
    return History(estimator.fit(x, y), columns, fallback)


def history_oof(data, cfg, train):
    exp = cfg["examples"]
    dates = np.array([b["date"] for b in data.bags])
    predictions = np.full(data.targets.shape, np.nan, dtype=np.float32)
    evidence = []
    for date in np.unique(dates[train]):
        earlier = train[dates[train] + exp["horizon_days"] < date]
        if len(np.unique(dates[earlier])) < exp["history_warmup_origins"] or not data.targets[earlier].any():
            continue
        here = train[dates[train] == date]
        baseline = fit_history(data.features[earlier], data.targets[earlier], len(FEATURES))
        predictions[here] = baseline.predict(data.features[here])
        evidence.append({"origin_ordinal": int(date), "last_history_origin": int(dates[earlier].max()),
                         "last_resolved_outcome": int(dates[earlier].max() + exp["horizon_days"]),
                         "earlier_buyer_dates": len(earlier)})
    return predictions, evidence


def pair_features(enc, item, category):
    passage = enc.projected[item]
    query = enc.query_projected[category]
    return np.concatenate([passage, query, passage * query, np.abs(passage - query),
                           enc.similarities[item, category, None],
                           enc.lexical[item]], axis=-1)


def pool(values, mask):
    valid = mask.any(axis=-1)
    scores = np.where(mask, values, -np.inf)
    winner = scores.argmax(axis=-1)
    pooled = np.take_along_axis(scores, winner[..., None], axis=-1).squeeze(axis=-1)
    return np.where(valid, pooled, 0.0), np.where(valid, winner, -1)


@dataclass
class Network:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @classmethod
    def init(cls, dimension, rng):
        return cls(rng.normal(0, np.sqrt(2/dimension), (dimension, 64)).astype(np.float32),
                   np.zeros(64, dtype=np.float32),
                   rng.normal(0, 0.004, 64).astype(np.float32),
                   np.zeros(1, dtype=np.float32))

    @property
    def parameters(self):
        return (self.w1, self.b1, self.w2, self.b2)

    def forward(self, x):
        return np.maximum(x @ self.w1 + self.b1, 0) @ self.w2 + self.b2

    def clone(self):
        return Network(*(p.copy() for p in self.parameters))


def adjustment(network, enc, candidates):
    b, c, n, k = candidates.shape
    items = candidates.reshape(b, c, n * k)
    valid = items >= 0
    category = np.broadcast_to(np.arange(c)[None, :, None], items.shape)
    flat = np.full(items.shape, -np.inf, dtype=np.float32)
    if valid.any():
        unique, inverse = np.unique(items[valid].astype(np.int64)*c + category[valid], return_inverse=True)
        scores = np.empty(len(unique), dtype=np.float32)
        for start in range(0, len(unique), 4096):
            section = unique[start:start+4096]
            scores[start:start+len(section)] = network.forward(pair_features(enc, section//c, section%c))
        flat[valid] = scores[inverse]
    pooled, winner = pool(flat, valid)
    return pooled, winner, flat.reshape(candidates.shape)


def sample_training(data, ids, negatives, seed):
    rng = np.random.default_rng(seed)
    bags, cats, weight = [], [], []
    for idx in ids:
        positive = np.flatnonzero(data.targets[idx])
        negative = np.flatnonzero(data.targets[idx] == 0)
        keep = min(len(negative), negatives)
        chosen = rng.choice(negative, keep, replace=False) if keep else negative[:0]
        selected = np.r_[positive, chosen]
        bags.extend([idx]*len(selected))
        cats.extend(selected)
        weight.extend([1.0]*len(positive) + ([len(negative)/keep]*keep if keep else []))
    return np.array(bags), np.array(cats), np.asarray(weight, dtype=np.float32)


def bce(y, logits):
    return np.logaddexp(0, logits) - y*logits


def train_network(data, enc, candidates, validation, ids, oof, p_valid, cfg, name):
    params = cfg["model"]
    rng = np.random.default_rng(params["seed"])
    enc.lexical = np.array([[c.intent, c.existing] for c in enc.chunks], dtype=np.float32)
    network = Network.init(enc.projected.shape[1]*4 + 3, rng)
    mom = [np.zeros_like(x) for x in network.parameters]
    var = [np.zeros_like(x) for x in network.parameters]
    vallog = logit(p_valid)
    best_loss = np.inf
    best = None
    history = []
    iteration = 0
    for epoch in range(params["epochs"]):
        bags, cats, weights = sample_training(data, ids, params["negatives_per_bag"],
                                              params["seed"] + epoch)
        permitted = candidates[bags, cats].reshape(len(bags), -1)[:, 0] >= 0
        bags, cats, weights = (values[permitted] for values in (bags, cats, weights))
        sample = rng.permutation(len(bags))
        for start in range(0, len(sample), params["batch_size"]):
            sel = sample[start:start+params["batch_size"]]
            b, c, w = bags[sel], cats[sel], weights[sel]
            items = candidates[b, c].reshape(len(b), -1)
            cats_for_items = np.broadcast_to(c[:, None], items.shape)
            x = pair_features(enc, np.maximum(items, 0), cats_for_items)
            hidden = np.maximum(x @ network.w1 + network.b1, 0)
            values = hidden @ network.w2 + network.b2
            pooled, winners = pool(values, items >= 0)
            chosen = np.arange(len(b)), winners
            pred = expit(logit(oof[b, c]) + pooled)
            err = (pred - data.targets[b, c]) * w / w.sum()
            win_x, win_h = x[chosen], hidden[chosen]
            dh = err[:, None] * network.w2 * (win_h > 0)
            grads = (win_x.T @ dh, dh.sum(axis=0), win_h.T @ err, np.asarray([err.sum()]))
            iteration += 1
            rate = params["learning_rate"]
            for i, (value, grad) in enumerate(zip(network.parameters, grads, strict=True)):
                mom[i] *= .9
                mom[i] += .1 * grad
                var[i] *= .999
                var[i] += .001 * grad**2
                if value.ndim == 2 or i == 2:
                    value *= 1 - rate * params["weight_decay"]
                value -= rate * (mom[i]/(1-.9**iteration))/(np.sqrt(var[i]/(1-.999**iteration))+1e-8)
        delta, _, _ = adjustment(network, enc, candidates[validation])
        loss = float(np.mean(bce(data.targets[validation], vallog + delta)))
        history.append({"epoch": epoch+1, "validation_log_loss": loss,
                        "retained_nonempty_training_examples": len(bags)})
        print(f"{name} epoch {epoch+1} validation log loss {loss:.5f}", flush=True)
        if loss < best_loss - 1e-7:
            best_loss, best, picked = loss, network.clone(), epoch
        if epoch - picked >= params["patience"]:
            break
    return best, history


def lexical_features(enc, candidates):
    best = candidates[:, :, 0, 0]
    cats = np.broadcast_to(np.arange(best.shape[1])[None, :], best.shape)
    found = best >= 0
    safe = np.maximum(best, 0)
    cosine = enc.similarities[safe, cats]
    # A calibrated semantic retrieval baseline. Empty bags preserve history.
    return np.stack([found, np.where(found, cosine - .75, 0)], axis=-1)


def fit_lexical(x, y, history):
    base = logit(history)
    def objective(coef):
        delta = x @ coef
        return np.mean(bce(y, base + delta)) + .0002*np.sum(coef**2)
    fit = minimize(objective, np.zeros(2), method="BFGS")
    return fit.x


def metrics(actual, predicted):
    y, p = np.asarray(actual).ravel(), np.asarray(predicted).ravel()
    return {"rows": len(y), "positives": int(y.sum()), "prevalence": float(y.mean()),
            "log_loss": float(log_loss(y, p, labels=[0,1])),
            "brier": float(brier_score_loss(y, p)),
            "average_precision": float(average_precision_score(y, p)) if y.any() else None,
            "mean_probability": float(p.mean())}


def runtime_settings(cfg):
    return {"examples": cfg["examples"], "encoder_revision": cfg["encoder"]["revision"],
            "alert_policy": cfg["alerts"].get("require_advance_cue", False),
            "retrieval": {name: cfg["model"][name] for name in
                          ("seed", "projection_dim", "top_notices", "chunks_per_notice")}}


def fit_history_models(data, cfg):
    groups = {s: np.array([b["id"] for b in data.bags if b["split"] == s])
              for s in ("train", "validation", "test")}
    train, val = groups["train"], groups["validation"]
    if any(not len(ix) for ix in groups.values()):
        raise ValueError("The coverage window leaves an empty train, validation or test split.")
    oof, oof_log = history_oof(data, cfg, train)
    eligible = train[np.isfinite(oof[train, 0])]
    if not len(eligible):
        raise ValueError("No resolved chronological warm-up data for text training.")
    history = fit_history(data.features[train], data.targets[train], len(FEATURES))
    availability = fit_history(data.features[train], data.targets[train], data.features.shape[-1])
    return {"history": history, "availability": availability, "groups": groups, "oof": oof,
            "eligible": eligible, "oof_log": oof_log, "dataset_hashes": data.manifest["hashes"],
            "example_config": cfg["examples"], "categories": data.categories}


def fit_models(data, enc, cfg):
    out = cfg["_output"]
    cache = out / "history-training.joblib"
    staged = joblib.load(cache) if cache.exists() else None
    if (not staged or staged["dataset_hashes"] != data.manifest["hashes"]
            or staged["categories"] != data.categories or staged["example_config"] != cfg["examples"]):
        staged = fit_history_models(data, cfg)
    groups, history, availability = staged["groups"], staged["history"], staged["availability"]
    train, val = groups["train"], groups["validation"]
    eligible, oof, oof_log = staged["eligible"], staged["oof"], staged["oof_log"]
    p_valid = history.predict(data.features[val])
    variants, retrieval_logs = {}, {}
    models = {"history": history, "availability": availability, "variants": variants, "group_ids": groups,
              "dataset_hashes": data.manifest["hashes"], "category_ids": data.categories,
              "model_version": "cpv-mil-v1", "runtime_settings": runtime_settings(cfg)}
    enc.lexical = np.array([[c.intent, c.existing] for c in enc.chunks], dtype=np.float32)
    for name, include in [("all_text", True), ("notice_only", False)]:
        finder = Retrieval(enc, cfg, include)
        candidates, counts, passages = finder.panel(data.bags)
        net, trace = train_network(data, enc, candidates, val, eligible, oof, p_valid, cfg, name)
        lexical = fit_lexical(lexical_features(enc, candidates[val]), data.targets[val], p_valid)
        variants[name] = {"network": net, "lexical": lexical, "trace": trace}
        admitted = {int(i) for i in np.unique(candidates[eligible]) if i >= 0 and enc.chunks[i].document >= 0}
        document_ids = {enc.chunks[i].document for i in admitted}
        retrieval_logs[name] = {
            "eligible_passages": int(passages.sum()), "eligible_notices": int(counts.sum()),
            "buyer_dates_with_notices_pruned": int((counts > finder.top).sum()),
            "retrieval_top_notices": finder.top, "retrieval_chunks_per_notice": finder.per,
            "train_attachment_chunks_retrieved": len(admitted),
            "train_attachment_documents_retrieved": len(document_ids),
            "train_attachment_documents_by_extraction": {
                extraction: sum(data.documents[i].extraction == extraction for i in document_ids)
                for extraction in sorted({data.documents[i].extraction for i in document_ids})
            },
        }
        np.save(out / f"retrieval-{name}.npy", candidates, allow_pickle=False)

    valid_candidates = np.load(out / "retrieval-all_text.npy", mmap_mode="r")[val]
    valid_adjust, winners, _ = adjustment(variants["all_text"]["network"], enc, valid_candidates)
    valid_score = expit(logit(p_valid)+valid_adjust)-p_valid
    if cfg["alerts"].get("require_advance_cue"):
        flat_candidates = valid_candidates.reshape(*valid_score.shape, -1)
        winner_chunks = np.take_along_axis(flat_candidates, np.maximum(winners, 0)[..., None], axis=-1).squeeze(-1)
        eligibility = np.array([advance_cue(data, chunk) for chunk in enc.chunks])
        valid_score = np.where((winner_chunks >= 0) & eligibility[np.maximum(winner_chunks, 0)], valid_score, 0)
    cuts, per_date = {data.bags[i]["date"] for i in val}, []
    for date in sorted(cuts):
        mask = np.array([data.bags[i]["date"] == date for i in val])
        ordered = np.sort(valid_score[mask][valid_score[mask] > 0])
        if len(ordered):
            per_date.append(float(ordered[-min(cfg["alerts"]["weekly_budget"], len(ordered))]))
    models["alert_threshold"] = float(np.median(per_date)) if per_date else 0.0
    joblib.dump(models, out / "checkpoint.joblib", compress=3)
    models["checkpoint_sha256"] = string_hash(out / "checkpoint.joblib")
    write_json(out / "training-report.json", {
        "version": models["model_version"], "checkpoint_sha256": models["checkpoint_sha256"],
        "history_out_of_fold": oof_log, "warmup_buyer_dates_excluded": len(train)-len(eligible),
        "training_negative_sampling": {"uniform_negatives_per_bag": cfg["model"]["negatives_per_bag"],
                                       "inclusion_probability": "min(k, n_negative) / n_negative; positives retained",
                                       "loss_weights": "inverse inclusion probability"},
        "scorer_train": {name: value["trace"] for name, value in variants.items()},
        "retrieval": retrieval_logs, "alert_threshold_incremental_probability": models["alert_threshold"],
    })
    return models
