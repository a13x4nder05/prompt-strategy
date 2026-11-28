"""Chronological replay, forecast metrics, and source-grounded review export."""

from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from hashlib import sha256
import json

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .data import Timeline, day, order_slice, write_json, write_jsonl
from .encoding import Encoded, Encoder, Retrieval, advance_cue, embed_cached, quote_text
from .model import adjustment, lexical_features, metrics


def date_label(value):
    return date.fromordinal(int(value)).isoformat()


def prepare_runtime(enc):
    enc.lexical = np.array([[c.intent, c.existing] for c in enc.chunks], dtype=np.float32)
    return enc


def predict(models, enc, design, candidates, name="all_text"):
    p0 = models["history"].predict(design)
    scorer = models["variants"][name]
    delta, _, pieces = adjustment(scorer["network"], enc, candidates)
    return p0, expit(logit(p0)+delta), delta, pieces


def citation(data, enc, chunk_id):
    chunk = enc.chunks[int(chunk_id)]
    notice = data.notices[chunk.notice]
    doc = data.documents[chunk.document] if chunk.document >= 0 else None
    original = quote_text(data, chunk)
    return {"notice_ref": notice.ref, "tender_id": notice.tender, "notice_type": notice.kind,
            "notice_title": notice.title, "document_id": doc.id if doc else None,
            "filename": doc.filename if doc else None, "file_path": doc.path if doc else None,
            "release_evidence": doc.proof if doc else "dated source notice",
            "release_source": doc.source_url if doc else notice.url,
            "extraction": doc.extraction if doc else None, "unread": doc.unread if doc else None,
            "page": chunk.page, "published_at": date_label(chunk.available),
            "quote": original[chunk.start:chunk.end], "url": notice.url,
            "chunk_id": int(chunk_id), "field": chunk.field, "source_start": chunk.start, "source_end": chunk.end}


def ranked(candidates, scores):
    ids, values = candidates.ravel(), scores.ravel()
    order = np.argsort(-values, kind="stable")
    return [(int(ids[i]), float(values[i])) for i in order if ids[i] >= 0]


def make_alerts(data, enc, bags, p0, probability, candidates, scores, cfg, checkpoint,
                threshold, require_text=True, limit=None, used=None, requested_category=None):
    alerts = []
    seen = used if used is not None else set()
    limit = cfg["alerts"]["weekly_budget"] if limit is None else limit
    if limit <= 0:
        return alerts
    dates = np.array([bag["date"] for bag in bags])
    for cutoff in np.unique(dates):
        here = np.flatnonzero(dates == cutoff)
        present = (candidates[here, :, 0, 0] >= 0)
        priority = probability[here] - p0[here] if require_text else probability[here]
        priority = np.where(present, priority, -np.inf)
        if requested_category is not None:
            priority[:, np.arange(len(data.categories)) != requested_category] = -np.inf
        rows = np.argsort(-priority, axis=None, kind="stable")
        emitted = 0
        for index in rows:
            local, category = np.unravel_index(index, priority.shape)
            rank = priority[local, category]
            if not np.isfinite(rank) or (require_text and (rank <= 0 or rank < threshold)):
                break
            b = here[local]
            sources = ranked(candidates[b, category], scores[b, category])
            if not sources:
                continue
            winner, value = sources[0]
            notice = data.notices[enc.chunks[winner].notice]
            if require_text and cfg["alerts"].get("require_advance_cue") and not advance_cue(data, enc.chunks[winner]):
                continue
            cpv = data.categories[category]
            key = (bags[b]["buyer"], notice.tender, cpv)
            if key in seen:
                continue
            seen.add(key)
            alternative = next(((i, s) for i, s in sources[1:] if enc.chunks[i].notice != enc.chunks[winner].notice), None)
            alert_id = sha256("|".join([*key, date_label(cutoff)]).encode()).hexdigest()[:16]
            alerts.append({
                "alert_id": alert_id, "as_of": date_label(cutoff), "buyer_key": bags[b]["buyer"],
                "buyer": bags[b]["buyer_name"], "target_cpv": cpv, "predicted_purchase": data.vocabulary[cpv],
                "horizon_days": cfg["examples"]["horizon_days"], "model_snapshot": checkpoint,
                "history_score": float(p0[b, category]), "forecast_score": float(probability[b, category]),
                "notice_adjustment": value,
                "removal_drop_log_odds": value-(alternative[1] if alternative else 0.0),
                "citations": [citation(data, enc, winner)],
                "runner_up": citation(data, enc, alternative[0]) if alternative else None,
                "_bag": bags[b]["id"], "_category": int(category),
            })
            emitted += 1
            if emitted >= limit:
                break
    return alerts


def outcome_map(data, alerts):
    result = []
    for a in alerts:
        tender = a["citations"][0]["tender_id"]
        source_notice = a["citations"][0]["notice_ref"]
        found = data.matches.get((a["_bag"], a["_category"]), [])
        calls = []
        for idx in found:
            n = data.notices[idx]
            calls.append({"notice_ref": n.ref, "tender_id": n.tender, "title": n.title, "url": n.url,
                          "text_excerpt": n.description[:600], "call_date": date_label(n.date),
                          "lead_days": n.date - day(a["as_of"]).toordinal(),
                          "procedure_relation": "same_dataset_procedure" if tender == n.tender else "distinct_ids_unverified"})
        result.append({"alert_id": a["alert_id"], "cited_notice": source_notice, "calls": calls,
                       "candidate_opportunity_only": True})
    return result


def summarize_alerts(outcomes, alerts):
    same = [c for x in outcomes for c in x["calls"] if c["procedure_relation"] == "same_dataset_procedure"]
    cross = [c for x in outcomes for c in x["calls"] if c["procedure_relation"] == "distinct_ids_unverified"]
    return {
        "alerts": len(alerts), "without_observed_matching_call": sum(not a["calls"] for a in outcomes),
        "with_any_observed_matching_call": sum(bool(a["calls"]) for a in outcomes),
        "distinct_later_tenders_same_procedure_id": len({c["tender_id"] for c in same}),
        "distinct_later_tenders_different_id_only": len({c["tender_id"] for c in cross}),
        "median_lead_days_same_procedure_candidates": float(np.median([c["lead_days"] for c in same])) if same else None,
        "verified_opportunities": None, "verification_status": "requires blind evidence and primary-portal project review",
    }


def clean_alerts(alerts):
    return [{key: value for key, value in alert.items() if not key.startswith("_")} for alert in alerts]


def shuffle_within_strata(data, bags, candidates, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for index, bag in enumerate(bags):
        if bag["notices"]:
            last = data.notices[bag["notices"][-1]]
            groups[bag["date"], last.cohort, min(4, len(bag["notices"]))].append(index)
    shuffled = candidates.copy()
    moved = 0
    for items in groups.values():
        if len(items) > 1:
            replaced = rng.permutation(items)
            shuffled[items] = candidates[replaced]
            moved += int(np.sum(np.asarray(items) != replaced))
    return shuffled, moved


def make_review(out, comparisons, outcomes, cfg):
    rng = np.random.default_rng(cfg["model"]["seed"])
    # Mix arms and omit provenance arm, forecast and later outcome to permit a blind review.
    chosen = []
    all_sources = set()
    for arm, items in comparisons.items():
        if not items:
            continue
        for idx in rng.permutation(len(items)):
            item = items[idx]
            key = item["citations"][0]["notice_ref"], item["target_cpv"]
            if key in all_sources:
                continue
            all_sources.add(key)
            chosen.append((arm, item))
            if sum(1 for name, _ in chosen if name == arm) >= cfg["alerts"]["review_sample_per_arm"]:
                break
    worklist, key_rows = [], []
    for k, i in enumerate(rng.permutation(len(chosen)), 1):
        arm, row = chosen[i]
        tag = f"R{k:02d}"
        worklist.append({"review_id": tag, "buyer": row["buyer"], "target_cpv": row["target_cpv"],
                         "target": row["predicted_purchase"], "source": row["citations"][0],
                         "judgment": None, "supported_product": None, "unknown_terms": None, "reviewer_reason": None})
        key_rows.append({"review_id": tag, "arm": arm, "alert_id": row["alert_id"],
                         "outcomes": outcomes.get(row["alert_id"])})
    write_jsonl(out / "review-blind.jsonl", worklist)
    write_jsonl(out / "review-key-reveal-after-judgment.jsonl", key_rows)
    return len(worklist)


def candidate_scope(data, enc, bags, ids, yc):
    pair_count, same_available, same_retained = 0, 0, 0
    for j, cat in zip(*np.nonzero(yc), strict=True):
        bag = bags[j]
        truth = {data.notices[item].tender for item in data.matches.get((bag["id"], cat), [])}
        all_earlier = {data.notices[n].tender for n in bag["notices"]}
        retained = {data.notices[enc.chunks[i].notice].tender for i in ids[j, cat].ravel() if i >= 0}
        pair_count += 1
        same_available += bool(truth & all_earlier)
        same_retained += bool(truth & retained)
    return {"positive_windows": pair_count, "with_same_tender_id_in_earlier_bag": same_available,
            "with_same_tender_id_retained_by_retrieval": same_retained,
            "different_procedure_ids_are_not_project_confirmation": True}


def rare_category_test(data, enc, models, cfg, bags):
    from sklearn.preprocessing import normalize

    supported = set(data.categories)
    rare = [code for code in data.manifest["category_training_outcomes"] if
            code not in supported and code in data.vocabulary]
    if not rare:
        return {"categories": 0, "status": "No eligible low-support categories."}
    encoder = Encoder(cfg["encoder"], cfg)
    queries = embed_cached(encoder, ["query: "+data.vocabulary[code] for code in rare],
                           cfg["_output"] / "embeddings.sqlite", cfg["encoder"]["batch_size"])
    rng = np.random.default_rng(cfg["model"]["seed"])
    dim = cfg["model"]["projection_dim"]
    projection = rng.normal(size=(enc.vectors.shape[1], dim)).astype(np.float32) / np.sqrt(dim)
    encoded = prepare_runtime(Encoded(enc.chunks, enc.vectors, queries, enc.projected,
                                      normalize(queries @ projection), enc.vectors @ queries.T))
    candidates, _, _ = Retrieval(encoded, cfg).panel(bags)
    tl = Timeline(data.notices, data.documents, data.events, cfg["examples"]["category_digits"])
    targets = np.zeros((len(bags), len(rare)), dtype=np.uint8)
    positions = {code: idx for idx, code in enumerate(rare)}
    horizon = cfg["examples"]["horizon_days"]
    design, tenders = [], set()
    for row, bag in enumerate(bags):
        buyer, date = bag["buyer"], bag["date"]
        availability = (len(bag["notices"]), len(bag["attachments"]),
                        sum(data.notices[i].kind == "prior_info" for i in bag["notices"]))
        design.append(tl.context(buyer, date, rare, availability))
        cohorts = set(data.coverage[date_label(date)])
        for _, idx in order_slice(tl.buyer_events[buyer], date, date+horizon):
            if data.notices[idx].cohort not in cohorts:
                continue
            for code in tl.codes[idx].intersection(positions):
                targets[row, positions[code]] = 1
                tenders.add(data.notices[idx].tender)
    history, full, _, _ = predict(models, encoded, np.stack(design), candidates)
    return {"categories": len(rare), "codes": rare, "distinct_later_tenders": len(tenders),
            "status": "Zero-shot transfer into low-support groups excluded from fitting and alert selection.",
            "history": metrics(targets, history), "shared_mil": metrics(targets, full)}


def evaluate(data, enc, models, cfg, checkpoint):
    out = cfg["_output"]
    ids = models["group_ids"]["test"]
    design, actual = data.features[ids], data.targets[ids]
    bags = [data.bags[i] for i in ids]
    all_text = np.load(out / "retrieval-all_text.npy", mmap_mode="r")[ids]
    notice_only = np.load(out / "retrieval-notice_only.npy", mmap_mode="r")[ids]
    p0, full, change, chunks = predict(models, enc, design, all_text)
    _, without_docs, _, _ = predict(models, enc, design, notice_only, "notice_only")
    availability = models["availability"].predict(design)
    lexical_des = lexical_features(enc, all_text)
    lexical = expit(logit(p0) + lexical_des @ models["variants"]["all_text"]["lexical"])
    swapped, moved = shuffle_within_strata(data, bags, all_text, cfg["model"]["seed"])
    _, shuffled, _, _ = predict(models, enc, design, swapped)
    series = {"history": p0, "history_with_availability": availability, "embedding_retrieval": lexical,
              "shared_mil_all_text": full, "shared_mil_notice_only": without_docs, "mil_shuffled_bags": shuffled}
    table = pd.DataFrame({"bag_id": np.repeat(ids, len(data.categories)),
                          "cpv": np.tile(data.categories, len(ids)), "outcome": actual.ravel(),
                          **{name: values.ravel() for name, values in series.items()}})
    with closing(duckdb.connect()) as db:
        db.register("predictions", table)
        db.execute("COPY predictions TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(out / "forecast-scores.parquet")])
    test_ids = set(ids.tolist())
    train_buyers = {data.bags[i]["buyer"] for i in models["group_ids"]["train"]}
    body = {"metrics": {name: metrics(actual, values) for name, values in series.items()},
            "trivial_brier_no_call": float(actual.mean()),
            "test_dates": sorted({date_label(bag["date"]) for bag in bags}),
            "distinct_positive_tenders": len({data.notices[i].tender for (b, _), calls in data.matches.items()
                                              if b in test_ids for i in calls}),
            "same_procedure_retrieval": candidate_scope(data, enc, bags, all_text, actual),
            "shuffled_buyer_dates": moved,
            "probabilities_calibrated_for_public_display": False}
    test_dates = np.array([bag["date"] for bag in bags])
    body["metrics_by_origin"] = {
        date_label(date): {name: metrics(actual[test_dates == date], values[test_dates == date])
                           for name, values in series.items() if name in {"history", "embedding_retrieval", "shared_mil_all_text"}}
        for date in np.unique(test_dates)
    }

    total_slice = []
    for c, cpv in enumerate(data.categories):
        total_slice.append({"scope": "cpv", "value": cpv, **metrics(actual[:, c], full[:, c])})
    for key, mask in {
        "no_notice": [not b["notices"] for b in bags],
        "one_notice": [len(b["notices"]) == 1 for b in bags],
        "2_to_4_notices": [2 <= len(b["notices"]) <= 4 for b in bags],
        "5_or_more_notices": [len(b["notices"]) > 4 for b in bags],
        "with_attachment": [bool(b["attachments"]) for b in bags],
        "with_attachment_over_50k_chars": [any(len(data.documents[i].text) > 50_000 for i in b["attachments"])
                                          for b in bags],
        "without_attachment": [not b["attachments"] for b in bags],
        "buyer_seen_in_training": [b["buyer"] in train_buyers for b in bags],
    }.items():
        if any(mask):
            total_slice.append({"scope": "bag", "value": key, **metrics(actual[mask], full[mask])})
        if key == "buyer_seen_in_training" and not all(mask):
            other = np.logical_not(mask)
            total_slice.append({"scope": "bag", "value": "new_since_training", **metrics(actual[other], full[other])})
    flat_candidates = all_text.reshape(*actual.shape, -1)
    winning_pos = chunks.reshape(flat_candidates.shape).argmax(axis=-1)
    winners = np.take_along_axis(flat_candidates, winning_pos[..., None], axis=-1).squeeze(-1)
    types = np.array([data.notices[chunk.notice].kind for chunk in enc.chunks])
    for kind in sorted(set(types)):
        mask = np.logical_and(winners >= 0, types[np.maximum(winners, 0)] == kind)
        if mask.any():
            total_slice.append({"scope": "winning_notice_type", "value": kind, **metrics(actual[mask], full[mask])})
    doc_mask = np.array([bool(b["attachments"]) for b in bags])
    if doc_mask.any():
        body["attachment_buyer_date_comparison"] = {
            "all_text": metrics(actual[doc_mask], full[doc_mask]),
            "notice_only": metrics(actual[doc_mask], without_docs[doc_mask]),
            "history": metrics(actual[doc_mask], p0[doc_mask]),
        }
    pd.DataFrame(total_slice).to_csv(out / "test-slices.csv", index=False)
    bins = np.array([0, .001, .0025, .005, .01, .025, .05, .1, .25, 1.01])
    cal = []
    for name, values in series.items():
        for low, high in zip(bins[:-1], bins[1:], strict=True):
            mask = (values >= low) & (values < high)
            if mask.any():
                cal.append({"model": name, "lower": low, "upper": high, "rows": int(mask.sum()),
                            "observed_rate": float(actual[mask].mean()), "mean_score": float(values[mask].mean())})
    pd.DataFrame(cal).to_csv(out / "calibration.csv", index=False)

    sem_scores = np.full(all_text.shape, -np.inf, dtype=np.float32)
    for c in range(len(data.categories)):
        selected = all_text[:, c] >= 0
        sem_scores[:, c][selected] = enc.similarities[all_text[:, c][selected], c]
    main = make_alerts(data, enc, bags, p0, full, all_text, chunks, cfg, checkpoint, models["alert_threshold"])
    # Fixed budgets for comparison, in a separate track from the validation threshold.
    mil_budget = make_alerts(data, enc, bags, p0, full, all_text, chunks, cfg, checkpoint, 0, False)
    sem = make_alerts(data, enc, bags, p0, lexical, all_text, sem_scores, cfg, checkpoint, 0, False)
    hist = make_alerts(data, enc, bags, p0, p0, all_text, sem_scores, cfg, checkpoint, 0, False)
    cue_candidates, _, _ = Retrieval(enc, cfg, advance_data=data).panel(bags)
    cue_present = cue_candidates[:, :, 0, 0] >= 0
    body["advance_cue_candidate_coverage"] = {
        "all_windows": int(cue_present.sum()),
        "positive_windows": int((cue_present & (actual > 0)).sum()),
        "all_positive_windows": int(actual.sum()),
        "covers_a_cue_not_confirmed_project_evidence": True,
    }
    # This research queue screens for an advance cue before choosing the winning
    # excerpt. It stays separate from the frozen forecast and deployment policy.
    _, cue_forecast, _, cue_scores = predict(models, enc, design, cue_candidates)
    cues = make_alerts(data, enc, bags, p0, cue_forecast, cue_candidates, cue_scores, cfg, checkpoint, 0, False)
    body["alert_replays"] = {}
    all_outcomes = {}
    for name, alerts in {"deployed_threshold": main, "mil_fixed_budget": mil_budget,
                         "retrieval_fixed_budget": sem, "history_fixed_budget": hist,
                         "exploratory_advance_cue_queue": cues}.items():
        outcomes = outcome_map(data, alerts)
        body["alert_replays"][name] = summarize_alerts(outcomes, alerts)
        all_outcomes.update({row["alert_id"]: row for row in outcomes})
        write_jsonl(out / f"alerts-{name}.jsonl", clean_alerts(alerts))
        write_jsonl(out / f"outcomes-{name}.jsonl", outcomes)
    for name, alerts in {"mil": mil_budget, "retrieval": sem, "history": hist}.items():
        by_type = Counter(a["citations"][0]["notice_type"] for a in alerts)
        body["alert_replays"][f"{name}_fixed_budget"]["source_notice_types"] = dict(by_type)
    body["review_rows"] = make_review(out, {"mil": mil_budget, "retrieval": sem,
                                           "exploratory_advance_cue": cues}, all_outcomes, cfg)
    main_outcomes = outcome_map(data, main)
    write_jsonl(out / "alerts.jsonl", clean_alerts(main))
    write_jsonl(out / "ranked-notices.jsonl", ({"alert_id": a["alert_id"], "as_of": a["as_of"],
        "target_cpv": a["target_cpv"], "winner": a["citations"][0], "runner_up": a["runner_up"],
        "removal_drop_log_odds": a["removal_drop_log_odds"]} for a in mil_budget))
    if cfg["examples"].get("evaluate_low_support", True):
        body["low_support_category_transfer"] = rare_category_test(data, enc, models, cfg, bags)
    write_json(out / "evaluation.json", body)
    return body


def live_bags(data, cutoff, cfg):
    # Live mode uses only past coverage, regardless of whether outcome rows were built.
    tl = Timeline(data.notices, data.documents, data.events, cfg["examples"]["category_digits"])
    active = tl.active(cutoff, cfg, supervised=False)
    bags, features = [], []
    for buyer, cohorts in tl.buyer_cohorts.items():
        if not any(first <= cutoff and cohort in active for cohort, first in cohorts.items()):
            continue
        latest = next(data.notices[idx] for d, idx in reversed(tl.buyer_notices[buyer]) if d <= cutoff)
        refs, docs, prior = tl.bag(buyer, cutoff, cfg["examples"]["lookback_days"], active)
        bags.append({"id": len(bags), "buyer": buyer, "buyer_name": latest.buyer_name,
                     "date": cutoff, "notices": refs, "attachments": docs})
        features.append(tl.context(buyer, cutoff, data.categories, (len(refs), len(docs), prior)))
    return bags, np.stack(features) if features else None


def score_as_of(data, enc, models, cfg, cutoff, checkpoint, category=None, buyer=None):
    bags, design = live_bags(data, cutoff, cfg)
    if buyer and bags:
        selected = [i for i, bag in enumerate(bags) if bag["buyer"] == buyer]
        design = design[selected]
        bags = [bags[i] for i in selected]
    if not bags:
        raise ValueError("No covered, known buyers at this cutoff.")
    if category and category not in data.categories:
        raise ValueError("The requested CPV is outside the trained category catalogue.")
    finder = Retrieval(enc, cfg)
    chosen, _, _ = finder.panel(bags)
    p0, full, delta, scores = predict(models, enc, design, chosen)
    requested = data.categories.index(category) if category else None
    alerts = make_alerts(data, enc, bags, p0, full, chosen, scores, cfg, checkpoint, models["alert_threshold"],
                         requested_category=requested)
    out = cfg["_output"]
    write_jsonl(out / f"alerts-as-of-{date_label(cutoff)}.jsonl", clean_alerts(alerts))
    leader = chosen.reshape(len(bags), len(data.categories), -1)
    score_flat = scores.reshape(leader.shape)
    win = np.argmax(score_flat, axis=-1)
    chunk_id = np.take_along_axis(leader, win[..., None], axis=-1).squeeze(axis=-1)
    output = pd.DataFrame({"buyer": np.repeat([bag["buyer"] for bag in bags], len(data.categories)),
                           "cpv": np.tile(data.categories, len(bags)), "history_score": p0.ravel(),
                           "forecast_score": full.ravel(), "text_adjustment": delta.ravel(),
                           "winning_chunk_id": chunk_id.ravel()})
    if category:
        output = output.loc[output.cpv == category]
    with closing(duckdb.connect()) as db:
        db.register("live_scores", output)
        db.execute("COPY live_scores TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
                   [str(out / f"scores-as-of-{date_label(cutoff)}.parquet")])
    return {"as_of": date_label(cutoff), "known_buyers": len(bags), "buyer_category_forecasts": len(output),
            "alerts": len(alerts), "model_snapshot": checkpoint}
