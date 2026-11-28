"""Source adapters, chronology and the reusable buyer/date/category panel."""

from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import re
import unicodedata

import duckdb
import joblib
import numpy as np
import pandas as pd
import yaml

FEATURES = (
    "category_calls_30", "category_calls_90", "category_calls_365",
    "days_since_category_call", "no_category_call", "all_calls_90",
    "market_category_calls_90", "market_share_90",
)
AVAILABILITY_FEATURES = ("notices", "attachments", "advance_notices")
PLACEHOLDER = re.compile(r"(?:ORG|OPT)-[0-9]+|0+|N/?A|UNKNOWN|NONE|-", re.I)
CORRECTION = {"corr", "can-modif", "change", "corrigendum"}


def read_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    cfg["_base"] = path.parent
    cfg["_output"] = resolve(cfg, cfg["output"])
    cfg["_output"].mkdir(parents=True, exist_ok=True)
    return cfg


def resolve(cfg, value):
    return cfg["_base"] / value if value is not None else None


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def day(value):
    return value if type(value) is date else date.fromisoformat(str(value)[:10])


def normalize_name(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value or "").casefold()))


def canonical_cpv(code):
    # Same check-digit normalization as the first-iteration Viran forecast.
    match = re.fullmatch(r"(\d{8})(?:-\d)?|(\d{2})", (code or "").strip())
    return (match[1] or match[2]) if match else None


def string_hash(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def parquet_path(value):
    with Path(value).open("rb") as f:
        if f.read(4) != b"PAR1":
            raise ValueError(f"Expected a downloaded Parquet payload at {value}.")
    return str(value)


def source_paths(cfg):
    return [parquet_path(resolve(cfg, cfg["dataset"][key])) for key in ("notices", "documents")]


def json_object(raw):
    try:
        obj = json.loads(raw or "{}")
        return obj if isinstance(obj, dict) else {}
    except (ValueError, TypeError):
        return {}


@dataclass
class Notice:
    ref: str
    tender: str
    source: str
    country: str
    date: int
    buyer: str
    buyer_name: str
    kind: str
    title: str
    description: str
    url: str
    cpvs: tuple
    lots: tuple
    subtype: str = ""
    language: str = ""
    aliases: tuple = ()
    forms: dict = field(default_factory=dict)

    @property
    def cohort(self):
        return f"{self.source}:{self.country}"


@dataclass
class Document:
    id: str
    notice: int
    date: int
    filename: str
    path: str
    extraction: str
    unread: str
    text: str
    proof: str
    source_url: str = ""


@dataclass
class Dataset:
    notices: list
    documents: list
    events: list
    bags: list
    categories: list
    vocabulary: dict
    features: np.ndarray
    targets: np.ndarray
    matches: dict
    coverage: dict
    manifest: dict


def _csv(path):
    if not path:
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def buyer_key(source, country, buyer_id, alias):
    identifier = (buyer_id or "").strip()
    if not source or not country or not identifier or PLACEHOLDER.fullmatch(identifier):
        return ""
    local = f"{source}:{country}:{identifier}"
    return alias.get(local, local)


def belgian_version(raw, filename):
    """Snapshot metadata ties one uniquely named public workspace version to activation."""
    name = unicodedata.normalize("NFC", filename or "")
    matches = []
    for item in raw.get("_workspace_documents") or []:
        versions = item.get("versions") or []
        for version in versions:
            payload = version.get("document") or {}
            if unicodedata.normalize("NFC", payload.get("originalFileName") or "") == name:
                matches.append((len(versions), version, payload))
    if len(matches) != 1:
        return None
    count, version, payload = matches[0]
    timestamp = version.get("activatedAt")
    if count != 1 or not timestamp or not payload.get("fileHash") or version.get("isRedacted"):
        return None
    try:
        return day(timestamp).toordinal(), f"Belgian e-Procurement workspace activation {version['id']}"
    except (ValueError, KeyError):
        return None


def load_sources(cfg):
    npath, dpath = source_paths(cfg)
    alias = {item["source_buyer"]: item["canonical_buyer"] for item in
             _csv(resolve(cfg, cfg["dataset"].get("aliases")))}
    proofs = {}
    for item in _csv(resolve(cfg, cfg["dataset"].get("document_availability"))):
        if not item["source_url"].startswith("https://"):
            raise ValueError("Attachment availability overrides require a source URL using HTTPS.")
        key = str(item["document_id"]), item["notice_ref"]
        if key in proofs:
            raise ValueError(f"Duplicate attachment proof {key[0]}.")
        proofs[key] = (day(item["available_at"]).toordinal(), "Reviewed public version", item["source_url"])
    stats, docstats, formats = Counter(), Counter(), Counter()
    notices, documents, refs = [], [], {}
    with closing(duckdb.connect()) as db:
        db.execute("SET TimeZone='UTC'")
        query = """
          SELECT notice_ref, CAST(tender_id AS VARCHAR), source, upper(trim(country)),
                 CAST(published_at AS DATE), buyer_id, buyer_name, notice_type,
                 title, description, url, cpv_codes, lots, raw
          FROM read_parquet(?) ORDER BY published_at, notice_ref
        """
        for row in db.execute(query, [npath]).fetchall():
            stats["notice_rows"] += 1
            ref, tender, source, country, published, ident, name, kind, title, desc, url, codes, lots, raw = row
            if not (ref and tender) or not published:
                stats["notice_unlinked_or_undated"] += 1
                continue
            key = buyer_key(source, country, ident, alias)
            if not key:
                stats["notices_unresolved_buyer"] += 1
            meta = json_object(raw)
            subtype = meta.get("notice-type") or meta.get("formType") or ""
            if isinstance(subtype, list):
                subtype = next(iter(subtype), "")
            language = meta.get("language") or meta.get("publication-language") or meta.get("lang") or ""
            lot_data = tuple({"lot_ref": item.get("lot_ref"), "title": item.get("title"),
                              "description": item.get("description"),
                              "cpvs": list(item.get("cpv_codes") or [])} for item in lots or [])
            explicit_procedure = meta.get("procedure-identifier") or meta.get("procedure-id")
            # An official UUID can safely corroborate duplicate portal exports for one buyer.
            identifiers = [explicit_procedure] if isinstance(explicit_procedure, str) else (explicit_procedure or [])
            tokens = tuple(sorted({x.lower() for x in identifiers if isinstance(x, str) and
                                   re.fullmatch(r"[0-9a-fA-F-]{36}", x)}))
            if ref in refs:
                stats["duplicate_notice_refs"] += 1
                continue
            refs[ref] = len(notices)
            forms = meta if source == "e_publicatie" and cfg["dataset"].get("belgian_activation_metadata") else {}
            notices.append(Notice(ref, tender, source, country, published.toordinal(), key, name or "",
                                  kind or "unclassified", title or "", desc or "", url or "",
                                  tuple(codes or []), lot_data, str(subtype), str(language), tokens, forms))
        # Read metadata for every row without materializing 1.6 GB of extracted text.
        inventory = db.execute("""
          SELECT CAST(document_id AS VARCHAR), notice_ref, CAST(tender_id AS VARCHAR),
                 filename, file_path, extraction, unread, coalesce(nullif(trim(text),'') IS NOT NULL,false)
          FROM read_parquet(?)
        """, [dpath])
        eligible = {}
        while batch := inventory.fetchmany(1024):
            for docid, ref, tender, name, path, extraction, unread, readable in batch:
                docstats["document_rows"] += 1
                if not readable:
                    docstats["missing_text"] += 1
                    continue
                docstats["documents_with_text"] += 1
                formats[(Path(path or name or "").suffix.lower(), extraction or "unclassified")] += 1
                source_idx = refs.get(ref)
                if source_idx is None or notices[source_idx].tender != tender:
                    docstats["unlinked_or_undated_notice"] += 1
                    continue
                notice = notices[source_idx]
                proof = proofs.get((docid, ref))
                if not proof and notice.forms:
                    version = belgian_version(notice.forms, name)
                    if version:
                        proof = (*version, notice.url)
                if not proof:
                    docstats["uncertain_attachment_availability"] += 1
                    continue
                if not notice.buyer:
                    docstats["unresolved_attachment_buyer"] += 1
                    continue
                release, reason, proof_url = proof
                eligible[(docid, ref, path or "", name or "")] = (
                    source_idx, max(release, notice.date), name or "", path or "",
                    extraction or "unclassified", unread or "", reason, proof_url)
        if eligible:
            selected = pd.DataFrame(list(eligible), columns=["docid", "ref", "path", "name"])
            db.register("chosen", selected)
            for docid, ref, file_path, filename, text in db.execute("""
                 SELECT chosen.docid, chosen.ref, chosen.path, chosen.name, any_value(d.text)
                 FROM read_parquet(?) d
                 JOIN chosen ON CAST(d.document_id AS VARCHAR)=chosen.docid AND d.notice_ref=chosen.ref
                      AND coalesce(d.file_path,'')=chosen.path AND coalesce(d.filename,'')=chosen.name
                 GROUP BY ALL HAVING count(DISTINCT sha256(d.text))=1
                 ORDER BY chosen.ref, chosen.docid, chosen.path, chosen.name
            """, [dpath]).fetchall():
                idx, published, name, path, how, unread, reason, proof_url = eligible.pop((docid, ref, file_path, filename))
                documents.append(Document(docid, idx, published, name, path, how, unread, text, reason, proof_url))
                docstats["verified_attachment_versions"] += 1
                if published > notices[idx].date:
                    docstats["attachment_later_than_notice"] += 1
            docstats["ambiguous_duplicate_attachment_versions"] += len(eligible)
    for notice in notices:
        notice.forms = {}
    return notices, documents, dict(stats), dict(docstats), formats


def cpvs_of(notice, digits):
    codes = [*notice.cpvs, *(code for lot in notice.lots for code in lot["cpvs"])]
    return {value[:digits] for code in codes if (value := canonical_cpv(code)) and len(value) >= digits}


def call_events(notices, stats):
    events, seen_tender, seen_official = [], set(), set()
    for idx, notice in enumerate(notices):
        if notice.kind != "competition":
            continue
        if notice.subtype.lower() in CORRECTION:
            stats["correction_competition_rows"] = stats.get("correction_competition_rows", 0) + 1
            continue
        official = {(notice.buyer, x) for x in notice.aliases if notice.buyer}
        if notice.tender in seen_tender or seen_official.intersection(official):
            stats["duplicate_or_later_competition_rows"] = stats.get("duplicate_or_later_competition_rows", 0) + 1
            seen_tender.add(notice.tender)
            continue
        seen_tender.add(notice.tender)
        seen_official.update(official)
        if notice.buyer:
            events.append(idx)
        else:
            stats["original_calls_without_identified_buyer"] = stats.get("original_calls_without_identified_buyer", 0) + 1
    return events


def vocabulary(cfg):
    digits = cfg["examples"]["category_digits"]
    with resolve(cfg, cfg["vocabulary"]["path"]).open(encoding="utf-8") as f:
        names = dict(csv.reader(f, delimiter="\t"))
    return {code[:digits]: text for code, text in names.items()
            if len(code) == 8 and code[digits:] == "0" * (8 - digits)}


def origins(cfg):
    exp = cfg["examples"]
    horizon = exp["horizon_days"]
    step = exp["step_days"]
    if min(horizon, step, exp["lookback_days"]) < 1:
        raise ValueError("Positive date windows and step are required.")
    periods = [(name, *(day(value).toordinal() for value in exp[name]))
               for name in ("train", "validation", "test")]
    for (name, _, end), (_, start, _) in zip(periods[:-1], periods[1:], strict=True):
        if end + horizon >= start:
            raise ValueError(f"The last {name} outcome must resolve strictly before the next split.")
    return [(t, split) for split, start, end in periods for t in range(start, end + 1, step)]


def month_labels(start, end):
    current = date.fromordinal(start).replace(day=1)
    stop = date.fromordinal(end)
    while current <= stop:
        yield current.strftime("%Y-%m")
        current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)


def order_slice(pairs, start, end):
    lo = bisect_right(pairs, (start, float("inf")))
    hi = bisect_right(pairs, (end, float("inf")))
    return pairs[lo:hi]


class Timeline:
    def __init__(self, notices, docs, events, digits):
        self.notices, self.documents, self.events = notices, docs, events
        self.buyer_notices = defaultdict(list)
        self.buyer_events = defaultdict(list)
        self.cat_events = defaultdict(list)
        self.market_events = defaultdict(list)
        self.codes = {}
        self.buyer_cohorts = defaultdict(dict)
        self.attachment_map = defaultdict(list)
        self.activity = Counter()
        for i, notice in enumerate(notices):
            if notice.buyer:
                self.buyer_notices[notice.buyer].append((notice.date, i))
                self.buyer_cohorts[notice.buyer].setdefault(notice.cohort, notice.date)
        for i in events:
            n = notices[i]
            self.codes[i] = cpvs_of(n, digits)
            self.buyer_events[n.buyer].append((n.date, i))
            self.activity[n.cohort, date.fromordinal(n.date).strftime("%Y-%m")] += 1
            for code in self.codes[i]:
                self.cat_events[n.buyer, code].append((n.date, i))
                self.market_events[code].append((n.date, i))
        for d, doc in enumerate(docs):
            self.attachment_map[doc.notice].append(d)

    def bag(self, buyer, cutoff, lookback, active_cohorts=None):
        refs = [idx for _, idx in order_slice(self.buyer_notices[buyer], cutoff-lookback, cutoff)]
        if active_cohorts is not None:
            refs = [idx for idx in refs if self.notices[idx].cohort in active_cohorts]
        attachments = [a for idx in refs for a in self.attachment_map[idx] if self.documents[a].date <= cutoff]
        prior = sum(self.notices[idx].kind == "prior_info" for idx in refs)
        return refs, attachments, prior

    @lru_cache(maxsize=1024)
    def category_frequency(self, cutoff, code):
        return len(order_slice(self.market_events[code], cutoff - 90, cutoff))

    def context(self, buyer, cutoff, cats, availability):
        overall = len(order_slice(self.buyer_events[buyer], cutoff - 90, cutoff))
        base = np.empty((len(cats), len(FEATURES) + len(AVAILABILITY_FEATURES)), dtype=np.float32)
        for row, code in enumerate(cats):
            past = self.cat_events.get((buyer, code), [])
            numbers = [len(order_slice(past, cutoff - lag, cutoff)) for lag in (30, 90, 365)]
            prior = bisect_right(past, (cutoff, float("inf")))
            gap = min(730, cutoff - past[prior-1][0]) if prior else 730
            market = self.category_frequency(cutoff, code)
            base[row] = [*np.log1p(numbers), np.log1p(gap), not prior, np.log1p(overall),
                         np.log1p(market), (numbers[1] + 0.5) / (overall + 5),
                         *np.log1p(availability)]
        return base

    def active(self, t, cfg, supervised=True):
        exp, cov = cfg["examples"], cfg["coverage"]
        start = t - exp["lookback_days"] + 1
        end = t + (exp["horizon_days"] if supervised else 0)
        if start < day(cov["start"]).toordinal() or (supervised and end > day(cov["end"]).toordinal()):
            return set()
        months = tuple(month_labels(start, end))
        return {cohort for cohort in cov["cohorts"]
                if all(self.activity[cohort, month] >= cov["min_calls_per_cohort_month"] for month in months)}


def build_dataset(cfg, verify_hash=True):
    path_n, path_d = source_paths(cfg)
    hashes = {"notices": string_hash(path_n), "documents": string_hash(path_d),
              "vocabulary": string_hash(resolve(cfg, cfg["vocabulary"]["path"]))}
    for optional in ("aliases", "document_availability"):
        if cfg["dataset"].get(optional):
            hashes[optional] = string_hash(resolve(cfg, cfg["dataset"][optional]))
    for key, expected in cfg["dataset"].get("expected_hashes", {}).items():
        if verify_hash and hashes[key] != expected:
            raise ValueError(f"{key} bytes differ from the configured snapshot fingerprint.")
    n, docs, stats, doc_stats, formats = load_sources(cfg)
    ev = call_events(n, stats)
    tl = Timeline(n, docs, ev, cfg["examples"]["category_digits"])
    codes = vocabulary(cfg)
    exp = cfg["examples"]
    window, horizon = exp["lookback_days"], exp["horizon_days"]
    supported = defaultdict(set)
    calendar = origins(cfg)
    active_by_date = {cut: tl.active(cut, cfg) for cut, _ in calendar}
    for cut, split in calendar:
        if split != "train":
            continue
        for idx in ev:
            item = n[idx]
            if cut < item.date <= cut+horizon and item.cohort in active_by_date[cut]:
                if tl.buyer_notices[item.buyer][0][0] <= cut:
                    for code in tl.codes[idx]:
                        supported[code].add(idx)
    cats = sorted(code for code, calls in supported.items()
                  if code in codes and len(calls) >= exp["min_train_distinct_calls"])
    if not cats:
        raise ValueError("There are no supported categories on eligible training outcomes.")
    positions = {code: i for i, code in enumerate(cats)}
    bags, features, labels, matches = [], [], [], {}
    coverage = {}
    for cut, split in calendar:
        active = active_by_date[cut]
        coverage[date.fromordinal(cut).isoformat()] = sorted(active)
        for buyer, cohorts in tl.buyer_cohorts.items():
            if not any(first <= cut and cohort in active for cohort, first in cohorts.items()):
                continue
            refs, attachments, prior = tl.bag(buyer, cut, window, active)
            recent = tl.buyer_notices[buyer]
            start = bisect_right(recent, (cut, float("inf")))
            latest = n[recent[start-1][1]]
            bag_id = len(bags)
            bags.append({"id": bag_id, "buyer": buyer, "buyer_name": latest.buyer_name,
                         "date": cut, "split": split, "notices": refs, "attachments": attachments})
            features.append(tl.context(buyer, cut, cats, (len(refs), len(attachments), prior)))
            outcome = defaultdict(list)
            for _, idx in order_slice(tl.buyer_events[buyer], cut, cut+horizon):
                if n[idx].cohort in active:
                    for code in tl.codes[idx].intersection(positions):
                        outcome[positions[code]].append(idx)
            y = np.zeros(len(cats), dtype=np.uint8)
            for cat, found in outcome.items():
                y[cat] = 1
                matches[bag_id, cat] = found
            labels.append(y)
    manifest = {"revision": cfg["dataset"]["revision"], "hashes": hashes,
                "timezone": "UTC end of day; date-only portal activation interpreted conservatively as the recorded day",
                "source_snapshot": {"notice_exclusions": stats, "attachment_eligibility": doc_stats},
                "format_inventory": [{"extension": ext, "extraction": how, "rows": count}
                                     for (ext, how), count in sorted(formats.items())],
                "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                "category_training_outcomes": {code: len(found) for code, found in sorted(supported.items())},
                "unresolved_call_links": "First competition per tender_id or official UUID within buyer; unlinked cross-portal copies may remain."}
    data = Dataset(n, docs, ev, bags, cats, codes, np.stack(features), np.stack(labels), matches, coverage, manifest)
    return data


def audit(data, out):
    events = set(data.events)
    dimensions = defaultdict(lambda: [0, 0, 0, set(), set(), 0, 0, 0, 0])
    collisions = defaultdict(set)
    prior = defaultdict(list)
    for idx, notice in enumerate(data.notices):
        key = (date.fromordinal(notice.date).strftime("%Y-%m"), notice.country, notice.source, notice.buyer)
        row = dimensions[key]
        row[0] += 1
        row[1] += idx in events
        row[2] += bool(notice.title or notice.description or any(x["description"] for x in notice.lots))
        row[3].add(notice.tender)
        row[4].update(cpvs_of(notice, 3))
        if notice.buyer and notice.buyer_name:
            collisions[notice.buyer].add(normalize_name(notice.buyer_name))
        if notice.buyer:
            prior[notice.buyer].append((notice.date, idx))
    for bag in data.bags:
        history = prior[bag["buyer"]]
        end = bisect_right(history, (bag["date"], float("inf")))
        latest = data.notices[bag["notices"][-1] if bag["notices"] else history[end-1][1]]
        key = (date.fromordinal(bag["date"]).strftime("%Y-%m"), latest.country, latest.source, bag["buyer"])
        row = dimensions[key]
        row[5] += 1
        row[6] += len(bag["notices"])
        row[7] += bool(bag["notices"])
        row[8] += bool(bag["attachments"])
    rows = [{"month": k[0], "country": k[1], "portal": k[2], "buyer": k[3], "notices": v[0],
             "original_calls": v[1], "fraction_with_notice_text": v[2]/v[0] if v[0] else None,
             "distinct_procedures": len(v[3]), "cpv_groups": len(v[4]), "eligible_buyer_dates": v[5],
             "available_earlier_notices": v[6], "buyer_dates_with_earlier_notice": v[7],
             "buyer_dates_with_attachment": v[8]} for k, v in sorted(dimensions.items())]
    pd.DataFrame(rows).to_csv(out / "audit-month-country-portal-buyer.csv", index=False)
    split = {}
    for name in ("train", "validation", "test"):
        subset = [bag for bag in data.bags if bag["split"] == name]
        ids = {bag["id"] for bag in subset}
        positive = {idx for (bag, _), matched in data.matches.items() if bag in ids for idx in matched}
        split[name] = {"buyer_dates": len(subset), "buyers": len({b["buyer"] for b in subset}),
                       "examples": len(subset)*len(data.categories), "positive_windows": int(data.targets[list(ids)].sum()),
                       "distinct_positive_tenders": len({data.notices[i].tender for i in positive}),
                       "distinct_dated_attachments": len({i for b in subset for i in b["attachments"]}),
                       "fraction_buyer_dates_with_notice": float(np.mean([bool(b["notices"]) for b in subset])) if subset else None,
                       "fraction_buyer_dates_with_attachment": float(np.mean([bool(b["attachments"]) for b in subset])) if subset else None}
    contributing = Counter((data.notices[data.documents[i].notice].kind, data.documents[i].extraction)
                           for i in {i for b in data.bags for i in b["attachments"]})
    summary = {"splits": split, "supported_categories": data.categories,
               "category_exclusions_with_training_events": sorted(set(data.manifest["category_training_outcomes"]) - set(data.categories)),
               "buyers_with_multiple_distinct_procedures": sum(len(tenders) > 1 for tenders in _buyer_procedures(data).values()),
               "known_buyer_original_calls": len(events),
               "notice_language_metadata": dict(Counter(n.language or "unknown" for n in data.notices).most_common(40)),
               "buyer_keys_with_multiple_names": {key: len(names) for key, names in collisions.items() if len(names) > 1},
               "contributing_attachments": [{"notice_type": tag, "extraction": how, "documents": count}
                                            for (tag, how), count in sorted(contributing.items())],
               "active_sample_cohorts": data.coverage, **data.manifest["source_snapshot"]}
    write_json(out / "audit.json", summary)
    write_json(out / "manifest.json", data.manifest)
    return summary


def _buyer_procedures(data):
    result = defaultdict(set)
    for notice in data.notices:
        if notice.buyer:
            result[notice.buyer].add(notice.tender)
    return result


def save_index(data, out):
    write_jsonl(out / "bags.jsonl", ({**b, "date": date.fromordinal(b["date"]).isoformat(),
                                    "notices": [data.notices[i].ref for i in b["notices"]],
                                    "attachments": [data.documents[i].id for i in b["attachments"]]}
                                   for b in data.bags))
    write_jsonl(out / "positive-events.jsonl", ({"bag": b, "category": data.categories[c],
        "events": [{"notice_ref": data.notices[idx].ref, "tender_id": data.notices[idx].tender,
                    "date": date.fromordinal(data.notices[idx].date).isoformat(), "url": data.notices[idx].url,
                    "cpvs": data.notices[idx].cpvs, "lots": data.notices[idx].lots} for idx in found]}
        for (b, c), found in data.matches.items()))
    with closing(duckdb.connect()) as db:
        rows = pd.DataFrame({"bag_id": np.repeat(np.arange(len(data.bags)), len(data.categories)),
                             "category": np.tile(data.categories, len(data.bags)), "label": data.targets.ravel()})
        db.register("example_index", rows)
        db.execute("COPY example_index TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(out / "examples.parquet")])
    joblib.dump(data, out / "panel.joblib", compress=2)
