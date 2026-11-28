"""Train separate evidence and publication-timing models from linked notices."""

import argparse
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
import re

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, Timeline, cpvs_of, day, month_labels, normalize_name, order_slice, read_config, read_jsonl, string_hash, write_json, write_jsonl
from .encoding import Encoder, embed_cached, quote_text
from .evaluate import citation, date_label
from .model import History, fit_history

BIN_ENDS = (30, 60, 90)
SEPARATE_PURCHASE = re.compile(
    r"(?i)\b(?:separate (?:tender|procurement)|(?:procured|purchased|tendered) separately|"
    r"excluded from (?:this|the current) (?:contract|tender|package)|"
    r"hankitaan erikseen|kilpailutetaan erikseen|erillinen (?:hankinta|kilpailutus)|"
    r"anskaffes separat|konkurranseutsettes separat|"
    r"upphandlas separat|separat upphandling|"
    r"marché distinct|fera l.objet d.un marché séparé|"
    r"afzonderlijk aanbesteed|gesondert (?:beschafft|ausgeschrieben))\b"
)


def linked_version(settings):
    return f"linked-evidence-v{settings.get('version', 1)}"


def review_chunk_ids(data, enc, n, candidates):
    if planning(n):
        return None
    eligible = set()
    for i in candidates:
        item = enc.chunks[i]
        quote = quote_text(data, item)[item.start:item.end]
        for match in SEPARATE_PURCHASE.finditer(quote):
            before = quote[max(0, match.start() - 28):match.start()]
            if not re.search(r"(?i)\b(?:not|never|no|ei|ikke|inte)\b[^.!?]*$", before):
                eligible.add(i)
                break
    return frozenset(eligible)


def planning(notice):
    subtype = notice.subtype.lower()
    return (notice.kind == "prior_info" and subtype not in {"veat", "pin-tran", "corr"}
            and not subtype.startswith("pin-cfc"))


def shared_identity(a, b):
    if a.tender == b.tender or set(a.aliases) & set(b.aliases):
        return True
    left, right = normalize_name(a.title), normalize_name(b.title)
    if min(len(left), len(right)) < 15:
        return False
    x, y = set(left.split()), set(right.split())
    return len(x & y) / len(x | y) >= .8


class Evidence:
    def __init__(self, enc, vocabulary, categories, cfg):
        self.enc = enc
        self.categories = tuple(sorted(categories))
        self.position = {code: i for i, code in enumerate(self.categories)}
        queries = {code: q for code, q in zip(cfg["_prepared_categories"], enc.queries, strict=True)}
        missing = [code for code in self.categories if code not in queries]
        if missing:
            encoder = Encoder(cfg["encoder"], cfg)
            prompts = ["query: " + vocabulary[code] for code in missing]
            values = embed_cached(encoder, prompts, cfg["_output"] / "embeddings.sqlite",
                                  cfg["encoder"]["batch_size"])
            queries.update(zip(missing, values, strict=True))
        vectors = np.stack([queries[code] for code in self.categories])
        rng = np.random.default_rng(cfg["model"]["seed"])
        dim = cfg["model"]["projection_dim"]
        projection = rng.normal(size=(vectors.shape[1], dim)).astype(np.float32) / np.sqrt(dim)
        self.query_projected = normalize(vectors @ projection)
        self.sim = enc.vectors @ vectors.T
        self.keep = cfg["linked"]["passages_per_notice"]
        self.by_notice = defaultdict(list)
        for i, chunk in enumerate(enc.chunks):
            self.by_notice[chunk.notice].append(i)
        self.retrieved = {}

    def candidates(self, notice, cutoff, code, allowed=None):
        key = notice, cutoff, code, allowed
        if key not in self.retrieved:
            ids = [i for i in self.by_notice.get(notice, ())
                   if self.enc.chunks[i].available <= cutoff and (allowed is None or i in allowed)]
            col = self.position[code]
            ranked = sorted(ids, key=lambda i: -self.sim[i, col])[:self.keep]
            self.retrieved[key] = (ranked, float(self.sim[ranked[0], col]) if ranked else -1.0)
        return self.retrieved[key]

    def features(self, ranked, code):
        col = self.position[code]
        vectors = self.enc.projected[ranked]
        q = np.broadcast_to(self.query_projected[col], vectors.shape)
        text_flags = np.array([[self.enc.chunks[i].intent, self.enc.chunks[i].existing] for i in ranked])
        return np.column_stack([vectors, q, vectors*q, abs(vectors-q), self.sim[ranked, col], text_flags])


def source_window(timeline, cfg, notice, start, end, boundary_counts=None):
    minimum = cfg["coverage"]["min_calls_per_cohort_month"]
    return all((boundary_counts.get((notice.cohort, month), timeline.activity[notice.cohort, month])
                if boundary_counts is not None else timeline.activity[notice.cohort, month]) >= minimum
               for month in month_labels(start, end))


def pair_examples(data, timeline, evidence, cfg, freeze):
    settings = cfg["linked"]
    if settings.get("version", 1) >= 2:
        return expanded_pairs(data, timeline, evidence, cfg, freeze)
    groups = defaultdict(list)
    for idx, notice in enumerate(data.notices):
        if planning(notice) and notice.buyer and notice.cohort in cfg["coverage"]["cohorts"]:
            groups[notice.buyer, notice.tender].append(idx)
    floor = day(cfg["coverage"]["start"]).toordinal()
    limit = cfg["linked"]["negatives_per_positive"]
    controls_days = cfg["linked"]["negative_lookback_days"]
    events, rows, features = set(), [], []
    for idx in data.events:
        call = data.notices[idx]
        if call.date >= freeze or call.cohort not in cfg["coverage"]["cohorts"]:
            continue
        earlier = [i for i in groups[call.buyer, call.tender]
                   if max(floor, call.date - BIN_ENDS[-1]) <= data.notices[i].date < call.date]
        if not earlier:
            continue
        # One anchor per observed procedure avoids weighting heavily revised notices more.
        anchor = earlier[0]
        lead = data.notices[anchor]
        possible = [(i, data.notices[i]) for _, i in order_slice(timeline.buyer_notices[call.buyer],
                                                                  lead.date-controls_days, lead.date)
                    if i != anchor and not shared_identity(data.notices[i], call)
                    and not shared_identity(data.notices[i], lead)
                    and data.notices[i].cohort in cfg["coverage"]["cohorts"]]
        if not possible:
            continue
        for code in sorted(timeline.codes[idx].intersection(evidence.position)):
            left, _ = evidence.candidates(anchor, lead.date, code)
            if not left:
                continue
            candidates = []
            for comparison, control in possible:
                right, cosine = evidence.candidates(comparison, lead.date, code)
                if right:
                    existing = any(evidence.enc.chunks[i].existing for i in right)
                    candidates.append((comparison, right, cosine, planning(control), existing))
            candidates.sort(key=lambda row: (row[3], row[4], row[2]), reverse=True)
            # Mix topically similar planning notices with already-published bids where present.
            selected = []
            if limit >= 2:
                selected = [next((r for r in candidates if r[3] == status), None) for status in (True, False)]
                selected = [r for r in selected if r is not None]
            selected += [r for r in candidates if r not in selected][:max(0, limit-len(selected))]
            for comparison, right, _, _, _ in selected:
                features.append((evidence.features(left, code), evidence.features(right, code)))
                events.add(call.tender)
                rows.append({
                    "cutoff": date_label(lead.date), "target_cpv": code, "notice_ref": lead.ref,
                    "comparison_notice_ref": data.notices[comparison].ref, "outcome_notice_ref": call.ref,
                    "outcome_date": date_label(call.date), "outcome_tender_id": call.tender,
                    "evidence": "same_buyer_and_procedure_id", "comparison": "topical_same_buyer_other_procedure",
                    "lead_chunk_ids": left, "comparison_chunk_ids": right,
                })
    # One total weight per distinct observed procurement, even with multiple CPVs.
    denominators = Counter(row["outcome_tender_id"] for row in rows)
    final_weights = [1 / denominators[row["outcome_tender_id"]] for row in rows]
    return features, np.asarray(final_weights), rows, events


def expanded_pairs(data, timeline, evidence, cfg, freeze):
    settings = cfg["linked"]
    floor = day(cfg["coverage"]["start"]).toordinal()
    cohorts = set(cfg["coverage"]["cohorts"])
    lookback = settings["negative_lookback_days"]
    limit = settings["negatives_per_positive"]
    by_identity, by_cohort = defaultdict(list), defaultdict(list)
    for i, n in enumerate(data.notices):
        if n.cohort not in cohorts or not n.buyer or not floor <= n.date < freeze:
            continue
        by_cohort[n.cohort].append((n.date, i))
        if planning(n):
            for key in {n.tender, *n.aliases}:
                by_identity[n.buyer, key].append(i)
    offer_codes = {i: cpvs_of(n, cfg["examples"]["category_digits"])
                   for candidates in by_cohort.values() for _, i in candidates
                   for n in (data.notices[i],)}
    features, weights, rows = [], [], []
    for call_id in data.events:
        call = data.notices[call_id]
        if not floor <= call.date < freeze or call.cohort not in cohorts:
            continue
        lead_ids = {i for key in {call.tender, *call.aliases} for i in by_identity[call.buyer, key]
                    if 0 < call.date - data.notices[i].date <= settings["max_lead_days"]}
        for code in sorted(timeline.codes[call_id].intersection(evidence.position)):
            leads = sorted(lead_ids, key=lambda i: (data.notices[i].date, data.notices[i].ref))
            for lead_id in leads:
                lead = data.notices[lead_id]
                left, _ = evidence.candidates(lead_id, lead.date, code)
                if not left:
                    continue
                targets = []
                for where, source, weight in (
                    ("same_buyer_other_procedure", timeline.buyer_notices[call.buyer], 1.0),
                    ("same_cohort_other_buyer", by_cohort[lead.cohort], 0.45),
                ):
                    choices = []
                    for _, other_id in order_slice(source, lead.date-lookback, lead.date):
                        other = data.notices[other_id]
                        if (other_id == lead_id or other_id not in offer_codes or
                                shared_identity(other, lead) or shared_identity(other, call)):
                            continue
                        if where == "same_cohort_other_buyer" and (
                            other.buyer == call.buyer or code not in offer_codes[other_id]
                        ):
                            continue
                        # Scope-matched competitive and award notices are particularly useful hard comparisons.
                        right, cosine = evidence.candidates(other_id, lead.date, code)
                        if right:
                            choices.append((code in offer_codes[other_id],not planning(other),
                                            cosine,other_id,right))
                    choices.sort(reverse=True)
                    targets.extend((other_id, code, right, where, weight)
                                   for _, _, _, other_id, right in choices[:limit])
                # A wrong target for the very same notice supplies contrast without learning buyer identity.
                observed = timeline.codes[call_id] | offer_codes[lead_id]
                alternatives = []
                for alt in evidence.categories:
                    if alt[:2] == code[:2] and alt not in observed:
                        right, cosine = evidence.candidates(lead_id, lead.date, alt)
                        if right:
                            alternatives.append((cosine,alt,right))
                targets.extend((lead_id, alt, right, "same_notice_unlisted_target", .35)
                               for _, alt, right in sorted(alternatives,reverse=True)[:2])
                if not targets:
                    continue
                for other_id, other_code, right, kind, weight in targets:
                    features.append((evidence.features(left,code),evidence.features(right,other_code)))
                    weights.append(weight)
                    rows.append({
                        "cutoff": date_label(lead.date), "target_cpv": code, "comparison_cpv": other_code,
                        "notice_ref": lead.ref, "comparison_notice_ref": data.notices[other_id].ref,
                        "outcome_notice_ref": call.ref, "outcome_date": date_label(call.date),
                        "outcome_tender_id": call.tender,
                        "evidence": "same_buyer_and_procedure_id" if lead.tender == call.tender
                                    else "same_buyer_and_official_procedure_uuid",
                        "comparison": kind, "lead_chunk_ids": left, "comparison_chunk_ids": right,
                    })
                break  # First usable anchor for this procurement and target.
    totals, reliability = Counter(), defaultdict(float)
    for row,w in zip(rows,weights,strict=True):
        project = row["outcome_tender_id"]
        totals[project] += w
        reliability[project] = max(reliability[project], w)
    weights = np.asarray([w * reliability[r["outcome_tender_id"]] / totals[r["outcome_tender_id"]]
                          for r,w in zip(rows,weights,strict=True)])
    for row, weight in zip(rows, weights, strict=True):
        row["pair_weight"] = float(weight)
    return features, weights, rows, set(totals)


def smooth_pool(x, weights, temperature, mask):
    scores = np.where(mask, (x @ weights)/temperature, -np.inf)
    value = temperature * (logsumexp(scores, axis=1) - np.log(mask.sum(axis=1)))
    derivative = np.einsum("np,npd->nd", softmax(scores, axis=1), x)
    return value, derivative


def fit_ranker(pairs, weights, cfg):
    if not pairs:
        raise ValueError("No trainable linked pairs with same-buyer hard comparisons before the cutoff.")
    temp = cfg["linked"]["rank_temperature"]
    l2 = cfg["linked"]["rank_l2"]
    size = max(len(x) for pair in pairs for x in pair)
    feature_count = pairs[0][0].shape[1]
    array = np.zeros((2,len(pairs),size,feature_count))
    mask = np.zeros(array.shape[:-1],dtype=bool)
    for i, pair in enumerate(pairs):
        for side, matrix in enumerate(pair):
            array[side,i,:len(matrix)] = matrix
            mask[side,i,:len(matrix)] = True
    weights = weights / weights.sum()

    def objective(parameters):
        left, dl = smooth_pool(array[0], parameters, temp, mask[0])
        right, dr = smooth_pool(array[1], parameters, temp, mask[1])
        margin = left - right
        value = np.dot(weights, np.logaddexp(0, -margin)) + l2 * np.dot(parameters,parameters)/2
        derivative = (weights*(expit(margin)-1)) @ (dl-dr) + l2*parameters
        return value, derivative

    fit = minimize(objective, np.zeros(feature_count), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Evidence ranker failed to converge: {fit.message}")
    return fit.x


def timing_examples(data, timeline, cfg, freeze, categories):
    """Keep resolved 30-day risk intervals; censor an interval with incomplete follow-up."""
    observed = {(data.notices[i].buyer,data.notices[i].tender): i for i in data.events
                if data.notices[i].date < freeze}
    chronology = data.notices
    floor = day(cfg["coverage"]["start"]).toordinal()
    boundary = date.fromordinal(freeze).replace(day=1).toordinal()
    boundary_month = date.fromordinal(freeze).strftime("%Y-%m")
    boundary_counts = {(cohort,boundary_month):0 for cohort in cfg["coverage"]["cohorts"]}
    for idx in observed.values():
        call = chronology[idx]
        if call.date >= boundary and call.cohort in cfg["coverage"]["cohorts"]:
            boundary_counts[call.cohort,boundary_month] += 1
    x, y, rows = [], [], []
    enrolled = set()
    for i, n in enumerate(chronology):
        if not (floor <= n.date < freeze and n.buyer and planning(n)
                and n.cohort in cfg["coverage"]["cohorts"]):
            continue
        proc = n.buyer,n.tender
        codes = sorted(cpvs_of(n,cfg["examples"]["category_digits"]).intersection(categories))
        if not codes or proc in enrolled:
            continue
        enrolled.add(proc)
        linked_call = observed.get(proc)
        call_date = chronology[linked_call].date if linked_call is not None else None
        if call_date is not None and call_date <= n.date:
            continue
        features = timeline.context(n.buyer,n.date,codes,(0,0,0))[:,:len(FEATURES)]
        for code, context in zip(codes, features, strict=True):
            delay = call_date - n.date if call_date is not None and code in timeline.codes[linked_call] else None
            for b, end in enumerate(BIN_ENDS):
                lower = BIN_ENDS[b-1] if b else 0
                if n.date+end >= freeze or not source_window(timeline,cfg,n,n.date+1,n.date+end,boundary_counts):
                    break
                event = delay is not None and lower < delay <= end
                x.append(np.r_[context,np.eye(len(BIN_ENDS))[b]])
                y.append(int(event))
                rows.append({"notice_ref":n.ref,"cpv":code,"origin":date_label(n.date),
                             "interval_end":date_label(n.date+end),"event":int(event),
                             "observed_call_ref":chronology[linked_call].ref if event else None})
                if event:
                    break
    if not x or not any(y):
        raise ValueError("No observed timing outcomes in complete risk intervals before the cutoff.")
    x, y = np.stack(x), np.asarray(y)
    if cfg["linked"].get("version",1) >= 2:
        counts = Counter((r["notice_ref"], r["interval_end"]) for r in rows)
        weights = np.asarray([1 / counts[r["notice_ref"], r["interval_end"]] for r in rows])
        for row, weight in zip(rows,weights,strict=True):
            row["risk_weight"] = float(weight)
        prior = float((weights @ y + .5)/(weights.sum()+1))
        estimator = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=0.08,max_iter=150)) if len(np.unique(y)) > 1 else None
        if estimator is not None:
            estimator.fit(x,y,standardscaler__sample_weight=weights,
                          logisticregression__sample_weight=weights)
        model = History(estimator,x.shape[1],prior)
    else:
        model=fit_history(x,y,x.shape[1])
    return model, rows


def train(data, enc, cfg, destination):
    freeze = day(cfg["linked"]["fit_before"]).toordinal()
    if freeze > day(cfg["coverage"]["end"]).toordinal():
        raise ValueError("The fit cutoff cannot exceed snapshot coverage.")
    if min(cfg["linked"]["negatives_per_positive"], cfg["linked"]["passages_per_notice"],
           cfg["linked"]["rank_temperature"], cfg["linked"]["rank_l2"]) <= 0:
        raise ValueError("Sampling limits, temperature and regularization must be positive.")
    timeline=Timeline(data.notices,data.documents,data.events,cfg["examples"]["category_digits"])
    categories = {code for idx in data.events if data.notices[idx].date < freeze
                  and data.notices[idx].cohort in cfg["coverage"]["cohorts"]
                  for code in timeline.codes[idx] if code in data.vocabulary}
    if not categories:
        raise ValueError("No CPV groups have recorded calls before the fit cutoff.")
    cfg = {**cfg,"_prepared_categories":data.categories}
    evidence=Evidence(enc,data.vocabulary,categories,cfg)
    pairs, weights, pair_rows, events=pair_examples(data,timeline,evidence,cfg,freeze)
    ranker=fit_ranker(pairs,weights,cfg)
    timing, timing_rows=timing_examples(data,timeline,cfg,freeze,categories)
    destination.mkdir(parents=True,exist_ok=True)
    filename=destination/"linked-model.joblib"
    version = linked_version(cfg["linked"])
    joblib.dump({"version":version,"rank_weights":ranker,"timing":timing,"fit_before":freeze,
                 "categories":evidence.categories,"bin_ends":BIN_ENDS,
                 "prepared_panel_sha":string_hash(cfg["_output"]/"panel.joblib"),
                 "encoded_sha":string_hash(cfg["_output"]/"encoded.joblib"),
                 "encoder":cfg["encoder"]["revision"],"settings":cfg["linked"]},filename,compress=3)
    write_jsonl(destination/"training-pairs.jsonl",pair_rows)
    write_jsonl(destination/"timing-risk-intervals.jsonl",timing_rows)
    end=day(cfg["coverage"]["end"]).toordinal()
    fitted_refs={r[k] for r in pair_rows for k in ("notice_ref","comparison_notice_ref","outcome_notice_ref")}
    fitted_refs.update(r["notice_ref"] for r in timing_rows)
    fitted_refs.update(r["observed_call_ref"] for r in timing_rows if r["observed_call_ref"])
    fitted_projects={(n.buyer,n.tender) for n in data.notices if n.ref in fitted_refs}
    heldout = [{"notice_ref":n.ref,"buyer_key":n.buyer,"origin":date_label(n.date)}
              for n in data.notices if n.buyer and n.cohort in cfg["coverage"]["cohorts"]
              and freeze <= n.date <= end-BIN_ENDS[-1]
              and (n.buyer,n.tender) not in fitted_projects
              and source_window(timeline,cfg,n,n.date+1,n.date+BIN_ENDS[-1])]
    write_jsonl(destination/"heldout-anchor-index.jsonl",heldout)
    result={"version":version,"dataset":data.manifest["revision"],"hashes":data.manifest["hashes"],
            "fit_before":date_label(freeze),"model_sha256":string_hash(filename),
            "pairs":len(pair_rows),"paired_distinct_tenders":len(events),
            "paired_target_categories":len({r["target_cpv"] for r in pair_rows}),
            "timing_intervals":len(timing_rows),
            "timing_positive_intervals":sum(r["event"] for r in timing_rows),
            "evaluation_anchors_reserved":len(heldout),"evaluated":False,
            "comparison_counts":dict(Counter(r["comparison"] for r in pair_rows)),
            "link_counts":dict(Counter(r["evidence"] for r in pair_rows))}
    write_json(destination/"training-manifest.json",result)
    return result


def rank_notice(evidence, bundle, index, origin, code, allowed=None):
    passages, cosine = evidence.candidates(index, origin, code, allowed)
    if not passages:
        return None, (), cosine
    values = evidence.features(passages,code) @ bundle["rank_weights"]
    temperature = bundle["settings"]["rank_temperature"]
    score = float(temperature*(logsumexp(values/temperature)-np.log(len(values))))
    order = np.argsort(-values,kind="stable")[:3]
    return score, [passages[int(i)] for i in order], cosine


def predict(data, enc, cfg, bundle, ref, code):
    if code not in bundle["categories"]:
        raise ValueError("CPV group was unavailable before the model cutoff.")
    idx=next((i for i,n in enumerate(data.notices) if n.ref==ref),None)
    if idx is None:
        raise ValueError("Unknown notice reference.")
    n=data.notices[idx]
    if not n.buyer:
        raise ValueError("The notice has no resolved buyer identity.")
    if n.date < bundle["fit_before"]:
        raise ValueError("Use a notice published on or after the model cutoff for as-of scoring.")
    cfg={**cfg,"_prepared_categories":data.categories,"linked":bundle["settings"]}
    encoder=Evidence(enc,data.vocabulary,[code],cfg)
    score, passages, _=rank_notice(encoder,bundle,idx,n.date,code)
    cites=[citation(data,enc,i) for i in passages]
    timeline=Timeline(data.notices,data.documents,data.events,cfg["examples"]["category_digits"])
    context=timeline.context(n.buyer,n.date,[code],(0,0,0))[0,:len(FEATURES)]
    # The timing head was fitted on planning notices announcing this category.
    # It does not supply cross-project probabilities for uncovered evidence.
    timing=None
    if planning(n) and code in cpvs_of(n,cfg["examples"]["category_digits"]):
        features=np.column_stack([np.tile(context,(len(BIN_ENDS),1)),np.eye(len(BIN_ENDS))])
        hazard=bundle["timing"].predict(features)
        timing=dict(zip(BIN_ENDS,(1-np.cumprod(1-hazard)).tolist(),strict=True))
    return {"origin":date_label(n.date),"buyer":n.buyer_name,"target_cpv":code,
            "target_description":data.vocabulary[code],"evidence_rank_score":score,
            "evidence_status":"requires_review","citations":cites,
            "observed_same_procedure_call_by_days":timing}


def review_queue(data, enc, cfg, bundle, destination, budget):
    """Create blinded research candidates. No later outcomes are read here."""
    if budget < 1:
        raise ValueError("The review budget must be positive.")
    cfg={**cfg,"_prepared_categories":data.categories,"linked":bundle["settings"]}
    evidence=Evidence(enc,data.vocabulary,bundle["categories"],cfg)
    index={n.ref:i for i,n in enumerate(data.notices)}
    options={"linked_ranker":[],"cosine_retrieval":[]}
    for row in read_jsonl(destination/"heldout-anchor-index.jsonl"):
        i=index[row["notice_ref"]]
        n=data.notices[i]
        source_codes=cpvs_of(n,cfg["examples"]["category_digits"])
        if not source_codes:
            continue
        allowed = (review_chunk_ids(data,enc,n,evidence.by_notice.get(i,()))
                   if bundle["settings"].get("version",1) >= 2 else None)
        if allowed is not None and not allowed:
            continue
        for group in evidence.categories:
            if group in source_codes:
                continue
            score, passages, cosine=rank_notice(evidence,bundle,i,n.date,group,allowed)
            if passages:
                options["linked_ranker"].append((score,i,group,passages[0]))
                options["cosine_retrieval"].append((cosine,i,group,evidence.candidates(i,n.date,group,allowed)[0][0]))
    combined=[]
    for method, rows in options.items():
        seen=set()
        for score,i,group,passage in sorted(rows,key=lambda row:-row[0]):
            n=data.notices[i]
            key=(n.buyer,n.tender)
            if key in seen:
                continue
            seen.add(key)
            combined.append((method,score,i,group,passage))
            if len(seen)>=budget:
                break
    rng=np.random.default_rng(cfg["model"]["seed"])
    blind, key=[],[]
    for j,k in enumerate(rng.permutation(len(combined)),1):
        method,score,i,group,passage=combined[k]
        n=data.notices[i]
        ref=f"L{j:03d}"
        blind.append({"id":ref,"as_of":date_label(n.date),"buyer":n.buyer_name,"target_cpv":group,
                      "target":data.vocabulary[group],"citation":citation(data,enc,passage),
                      "project_match":"unverified"})
        key.append({"id":ref,"method":method,"rank_score":float(score),"source_tender_id":n.tender})
    write_jsonl(destination/"cross-cpv-review-blind.jsonl",blind)
    write_jsonl(destination/"cross-cpv-review-key.jsonl",key)
    return {"review_candidates":len(blind),"budget_per_method":budget,"outcomes_scored":False}


def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["train","score","review-queue"])
    parser.add_argument("--config",type=Path,default=Path("config.yaml"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--notice-ref")
    parser.add_argument("--cpv")
    parser.add_argument("--budget",type=int,default=20)
    args=parser.parse_args()
    try:
        cfg=read_config(args.config)
        out=cfg["_output"]
        destination=args.output or out/f"linked-v{cfg['linked'].get('version',1)}"
        audit=json.loads((out/"encoding-audit.json").read_text())
        if audit["encoder_revision"] != cfg["encoder"]["revision"]:
            raise ValueError("The configured encoder and prepared cache differ.")
        data=joblib.load(out/"panel.joblib")
        enc=joblib.load(out/"encoded.joblib")
        if args.action=="train":
            result=train(data,enc,cfg,destination)
        else:
            bundle=joblib.load(destination/"linked-model.joblib")
            if bundle["prepared_panel_sha"]!=string_hash(out/"panel.joblib") or bundle["encoded_sha"]!=string_hash(out/"encoded.joblib"):
                raise ValueError("Checkpoint and prepared evidence archive differ.")
            if args.action=="score":
                if not args.notice_ref or not args.cpv:
                    raise ValueError("Scoring requires --notice-ref and --cpv.")
                result=predict(data,enc,cfg,bundle,args.notice_ref,args.cpv)
            else:
                result=review_queue(data,enc,cfg,bundle,destination,args.budget)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (ValueError,FileNotFoundError) as exc:
        parser.exit(2,f"{exc}\n")


if __name__=="__main__":
    main()
