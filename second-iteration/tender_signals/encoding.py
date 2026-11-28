"""Frozen multilingual passage features and as-of retrieval."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import re
import sqlite3
from threading import local
import unicodedata

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from .data import resolve, write_json, write_jsonl


PAGE = re.compile(r"(?im)^\s*---\s*page\s+(\d+)\s*---\s*$")
EMAIL = re.compile(r"[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}")
CONTACT = re.compile(r"(?i)^\s*(?:contact(?: person)?|e-?mail|tél(?:éphone)?|telephone|phone|fax|kontakt|puhelin|sähköposti)\s*[:+]|^\s*\+\d[\d ()-]{7,}")
FORWARD = re.compile(
    r"(?i)\b(?:will be purchased|will be procured|purchase separately|procured separately|separate procurement|"
    r"separate tender|future procurement|planned procurement|market consultation|"
    r"hankitaan erikseen|erillinen hankinta|tuleva hankinta|markkinavuoropuhelu|"
    r"anskaffes separat|separat anskaffelse|skal anskaffe|markedsdialog|"
    r"upphandlas separat|kommande upphandling|marknadsdialog|"
    r"sera acheté séparément|consultation du marché|marché à venir|"
    r"afzonderlijk aanbesteed|marktconsultatie|spätere ausschreibung|"
    r"gesondert beschafft|[aà] l['’]avenir)\b"
)
EXISTING = re.compile(
    r"(?i)\b(?:existing equipment|relocat\w* existing|no new purchase|already purchased|"
    r"existing contract|olemassa olev\w* laitt\w*|eksisterende utstyr|befintlig utrustning|"
    r"matériel existant|bestaande apparatuur|vorhandene geräte)\b"
)


@dataclass(frozen=True)
class Chunk:
    notice: int
    document: int
    available: int
    page: int | None
    field: str
    start: int
    end: int
    digest: str
    intent: float
    existing: float


@dataclass
class Encoded:
    chunks: list
    vectors: np.ndarray
    queries: np.ndarray
    projected: np.ndarray
    query_projected: np.ndarray
    similarities: np.ndarray


class Encoder:
    def __init__(self, config, cfg):
        self.config, self.root = config, cfg
        self.kind = config["kind"]
        self.revision = config["revision"]
        self.tokenizer = None
        self.dim = 384
        if self.kind == "e5":
            import onnxruntime as ort
            from tokenizers import Tokenizer

            directory = resolve(cfg, config["directory"])
            self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
            self.tokenizer.no_padding()
            self.tokenizer.no_truncation()
            options = ort.SessionOptions()
            options.intra_op_num_threads = config.get("threads", 4)
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(directory / "model.onnx"), options,
                                                providers=["CPUExecutionProvider"])
            self.input_names = {item.name for item in self.session.get_inputs()}
            self.pad = self.tokenizer.token_to_id("<pad>")
        elif self.kind == "hash":
            self.hash_word = HashingVectorizer(n_features=256, ngram_range=(1, 2), alternate_sign=True)
            self.hash_char = HashingVectorizer(n_features=128, analyzer="char_wb",
                                               ngram_range=(3, 5), alternate_sign=True)
        else:
            raise ValueError(f"Unknown encoder {self.kind!r}.")

    def offsets(self, text):
        if self.tokenizer:
            return self.tokenizer.encode(text, add_special_tokens=False).offsets
        return [m.span() for m in re.finditer(r"\S+", text)]

    def encode(self, items):
        if self.kind == "hash":
            vectors = np.concatenate([self.hash_word.transform(items).toarray(),
                                      self.hash_char.transform(items).toarray()], axis=1)
            return normalize(vectors.astype(np.float32), axis=1)
        inputs = [item.ids for item in self.tokenizer.encode_batch(items)]
        if max(map(len, inputs)) > 512:
            raise ValueError("E5 input exceeds 512 tokens after adding its query or passage prefix.")
        width = max(map(len, inputs))
        ids = np.full((len(inputs), width), self.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, values in enumerate(inputs):
            ids[row, :len(values)] = values
            mask[row, :len(values)] = 1
        all_inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        output = self.session.run(None, {key: all_inputs[key] for key in self.input_names})[0]
        if output.ndim == 3:
            output = (output * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        return normalize(output.astype(np.float32), axis=1)


def sections(text):
    markers = list(PAGE.finditer(text))
    if not markers:
        return [(None, 0, len(text))]
    return ([(None, 0, markers[0].start())] if markers[0].start() else []) + [
        (int(mark[1]), mark.end(), markers[i+1].start() if i+1 < len(markers) else len(text))
        for i, mark in enumerate(markers)
    ]


def useful_ranges(text, pages):
    # Remove contact lines and repeated short page headers by splitting ranges.
    # Every admitted quote is still an unmodified substring of the archive.
    headers = Counter()
    if len(pages) >= 3:
        for _, start, stop in pages:
            lines = [line.strip() for line in text[start:stop].splitlines() if line.strip()][:3]
            headers.update({line.casefold() for line in lines if 8 <= len(line) <= 110})
    for page, start, stop in pages:
        last, cursor = start, start
        for line in text[start:stop].splitlines(keepends=True):
            edge = cursor + len(line)
            if EMAIL.search(line) or CONTACT.search(line) or headers[line.strip().casefold()] >= 3:
                if cursor > last:
                    yield page, last, cursor
                last = edge
            cursor = edge
        if stop > last:
            yield page, last, stop


def chunk_text(text, encoder, size, overlap):
    for page, start, end in useful_ranges(text, sections(text)):
        offsets = [(a, b) for a, b in encoder.offsets(text[start:end]) if b > a]
        if not offsets:
            continue
        for i in range(0, len(offsets), size - overlap):
            a, b = start + offsets[i][0], start + offsets[min(i+size, len(offsets))-1][1]
            if b > a and text[a:b].strip():
                yield page, a, b
            if i + size >= len(offsets):
                break


def quote_text(data, chunk):
    notice = data.notices[chunk.notice]
    if chunk.document >= 0:
        return data.documents[chunk.document].text
    if chunk.field.startswith("lot:"):
        _, idx, field = chunk.field.split(":")
        return notice.lots[int(idx)][field] or ""
    return getattr(notice, chunk.field)


def advance_cue(data, chunk):
    notice = data.notices[chunk.notice]
    return bool(chunk.intent or (notice.kind == "prior_info" and
                                 notice.subtype.lower() not in {"veat", "pin-tran"}))


def _key(revision, text):
    return sha256((revision + "\0" + text).encode()).hexdigest()


def embed_cached(encoder, items, cache_path, batch_size):
    unique = list(dict.fromkeys(items))
    keys = {item: _key(encoder.revision, item) for item in unique}
    embedded = {}
    with closing(sqlite3.connect(cache_path)) as db:
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY, embedding BLOB)")
        for i in range(0, len(unique), 400):
            group = unique[i:i+400]
            values = [keys[item] for item in group]
            sql = ",".join("?" for _ in values)
            embedded.update({key: np.frombuffer(value, dtype=np.float32) for key, value in
                             db.execute(f"SELECT id, embedding FROM vectors WHERE id IN ({sql})", values)})
        missing = [item for item in unique if keys[item] not in embedded]
        if missing:
            print(f"Encoding {len(missing):,} uncached texts with {encoder.revision}", flush=True)
        # Group similar sequence lengths to lower padding and ONNX CPU time.
        missing.sort(key=len)
        workers = min(encoder.config.get("workers", 1), 4) if encoder.kind == "e5" else 1
        state = local()

        def calculate(group):
            if workers == 1:
                return encoder.encode(group)
            if not hasattr(state, "encoder"):
                state.encoder = Encoder(encoder.config, encoder.root)
            return state.encoder.encode(group)

        groups = [missing[i:i+batch_size] for i in range(0, len(missing), batch_size)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (group, values) in enumerate(zip(groups, pool.map(calculate, groups), strict=True), 1):
                records = [(keys[item], vec) for item, vec in zip(group, values, strict=True)]
                with db:
                    db.executemany("INSERT OR IGNORE INTO vectors VALUES (?, ?)",
                                   [(key, vec.tobytes()) for key, vec in records])
                embedded.update(records)
                if i % 100 == 0:
                    print(f"Encoded {min(i*batch_size,len(missing)):,}/{len(missing):,}", flush=True)
    return np.stack([embedded[keys[item]] for item in items])


def build_encodings(data, cfg, include_replay_sources=True, cache_path=None):
    config = cfg["encoder"]
    encoder = Encoder(config, cfg)
    size, overlap = config["passage_tokens"], config["overlap"]
    if not 0 <= overlap < size <= 450:
        raise ValueError("Use 0 <= overlap < passage_tokens <= 450.")
    useful_notices = {i for b in data.bags for i in b["notices"]}
    useful_docs = {i for b in data.bags for i in b["attachments"]}
    if include_replay_sources and not cfg.get("synthetic", False):
        # Enable as-of replay after the final held-out origin using the same frozen encoder.
        cohorts = set(cfg["coverage"]["cohorts"])
        from .data import day
        floor = day(cfg["coverage"]["start"]).toordinal()
        useful_notices.update(i for i, n in enumerate(data.notices) if n.buyer and
                              n.cohort in cohorts and n.date >= floor)
        useful_docs.update(i for i, d in enumerate(data.documents) if d.notice in useful_notices)
    chunks, payloads = [], []
    emitted = set()

    def add(i, doc, availability, field, text):
        for page, start, end in chunk_text(text, encoder, size, overlap):
            passage = text[start:end]
            # Dedupe only within the same release/source class so comparison and as-of date remain valid.
            simple = " ".join(unicodedata.normalize("NFKC", passage).casefold().split())
            digest = sha256(simple.encode()).hexdigest()
            key = (i, doc >= 0, availability, digest)
            if key in emitted:
                continue
            emitted.add(key)
            payloads.append("passage: " + " ".join(passage.split()))
            chunks.append(Chunk(i, doc, availability, page, field, start, end, digest,
                                float(bool(FORWARD.search(passage))), float(bool(EXISTING.search(passage)))))

    for i in sorted(useful_notices):
        n = data.notices[i]
        for field in ("title", "description"):
            add(i, -1, n.date, field, getattr(n, field))
        for k, lot in enumerate(n.lots):
            for field in ("title", "description"):
                if lot[field]:
                    add(i, -1, n.date, f"lot:{k}:{field}", lot[field])
    for doc in sorted(useful_docs):
        d = data.documents[doc]
        add(d.notice, doc, d.date, "document", d.text)
    if not chunks:
        raise ValueError("No text passages are available for the selected panel.")
    query = ["query: " + data.vocabulary[code] for code in data.categories]
    cache = cache_path or cfg["_output"] / "embeddings.sqlite"
    combined = embed_cached(encoder, payloads + query, cache, config["batch_size"])
    vectors, queries = combined[:len(chunks)], combined[len(chunks):]
    rng = np.random.default_rng(cfg["model"]["seed"])
    dimension = cfg["model"]["projection_dim"]
    # Fixed random projection. No held-out statistics are used in embedding compression.
    projection = rng.normal(size=(vectors.shape[1], dimension)).astype(np.float32) / np.sqrt(dimension)
    enc = Encoded(chunks, vectors, queries, normalize(vectors @ projection), normalize(queries @ projection),
                  vectors @ queries.T)
    joblib.dump(enc, cfg["_output"] / "encoded.joblib", compress=2)
    write_jsonl(cfg["_output"] / "passages.jsonl", ({
        **vars(chunk), "notice_ref": data.notices[chunk.notice].ref,
        "document_id": data.documents[chunk.document].id if chunk.document >= 0 else None,
    } for chunk in chunks))
    audit = {
        "encoder_revision": encoder.revision, "passages": len(chunks), "attachment_passages": sum(c.document >= 0 for c in chunks),
        "distinct_contributing_documents": len({c.document for c in chunks if c.document >= 0}),
        "extraction": dict(Counter(data.documents[i].extraction for i in {c.document for c in chunks if c.document >= 0})),
    }
    write_json(cfg["_output"] / "encoding-audit.json", audit)
    return enc


class Retrieval:
    def __init__(self, encoded, cfg, documents=True, advance_data=None):
        self.encoded = encoded
        self.top = cfg["model"]["top_notices"]
        self.per = cfg["model"]["chunks_per_notice"]
        self.groups = defaultdict(list)
        for i, chunk in enumerate(encoded.chunks):
            if (documents or chunk.document < 0) and (advance_data is None or advance_cue(advance_data, chunk)):
                self.groups[chunk.notice].append(i)

    @lru_cache(maxsize=9000)
    def notice(self, notice, available_docs):
        enc = self.encoded
        ids = np.array([i for i in self.groups[notice] if enc.chunks[i].document < 0 or
                        enc.chunks[i].document in available_docs], dtype=np.int32)
        if not len(ids):
            return None
        scores = enc.similarities[ids]
        k = min(self.per, len(ids))
        positions = np.argsort(-scores, axis=0, kind="stable")[:k]
        best = np.full((self.per, scores.shape[1]), -1, dtype=np.int32)
        best[:k] = ids[positions]
        return np.take_along_axis(scores, positions, axis=0)[0], best, len(ids)

    def bag(self, bag):
        enc = self.encoded
        refs = bag["notices"]
        allowed = defaultdict(set)
        # Use only documents put in the as-of bag and defend against malformed input.
        active = set(bag["attachments"])
        for idx in refs:
            allowed[idx] = frozenset(enc.chunks[i].document for i in self.groups[idx]
                                     if enc.chunks[i].document in active and enc.chunks[i].available <= bag["date"])
        candidates = [result for idx in refs if (result := self.notice(idx, allowed[idx])) is not None]
        count = len(enc.queries)
        result = np.full((count, self.top, self.per), -1, dtype=np.int32)
        if not candidates:
            return result, 0, 0
        order = np.argsort(-np.stack([entry[0] for entry in candidates]), axis=0, kind="stable")[:self.top].T
        by_notice = np.stack([entry[1] for entry in candidates])
        result[:, :order.shape[1], :] = by_notice[order, :, np.arange(count)[:, None]]
        return result, len(candidates), sum(entry[2] for entry in candidates)

    def panel(self, bags):
        candidates, n_notices, n_passages = [], [], []
        for bag in bags:
            ids, notices, passages = self.bag(bag)
            candidates.append(ids)
            n_notices.append(notices)
            n_passages.append(passages)
        return np.stack(candidates), np.array(n_notices), np.array(n_passages)
