# Implementation brief for Codex — early tender signals from procurement notices

## Mission and deliverable

Build a working Python pipeline that learns from historical procurement outcomes to flag earlier notices that carry advance evidence of a future purchase by a specific public buyer in a specific product category. Then use the flagged notice text to write a short, source-grounded supplier alert. Implement, run and evaluate the pipeline. Inspect the existing repository first and reuse its ingestion, buyer history model, test conventions and CLI where possible.

Viran’s hackathon rewards creative signals, real dated examples and interpretable reasoning. A useful output is “Hospital A may procure endoscopy towers separately. This paragraph in its earlier renovation specification explains why.” A general score for “hospital likely to publish something” does little for a supplier. The construction notice may have a different CPV (Common Procurement Vocabulary) from the predicted equipment tender. Preserve cross-category clues.

The forecast supplies weak supervision. We observe subsequent calls, but have no labels identifying which earlier notices predicted them. Train one shared scorer across buyers and categories. Its scores rank candidate evidence. The downstream language model examines evidence and writes the alert. It must be possible to train and evaluate without calling an LLM. No model performance or verified case in this brief is assumed.

Sources:

- Challenge: https://prompthack.aaltoes.com/hackathon-05/challenges/viran
- Dataset and access terms: https://huggingface.co/datasets/viran-ai/win-before-the-tender-drops
- Methodological inspiration: Ning et al., Modeling Precursors for Event Forecasting via Nested Multi-Instance Learning, https://arxiv.org/abs/1602.08033 . Our CPV-conditioned scorer, history baseline and notice pooling are adaptations.

## 1. Acquire and audit data

Use the approved local copy if available. Otherwise the user must have accepted the gated dataset conditions in Hugging Face and authenticated with a read token. Read credentials through the standard HF client. Keep tokens and raw data out of git and logs. Pin and record the dataset revision. A typical download after authentication is:

```bash
hf download viran-ai/win-before-the-tender-drops --repo-type dataset --local-dir data/raw/viran
```

Expect data/notices.parquet and data/documents.parquet under the download directory. Inspect actual columns, nested types, languages, nulls and dates using DuckDB or PyArrow before coding assumptions into adapters. The dataset card describes 28,524 notices across 12,850 procedures and 55,393 files for 5,877 procedures. Notice types include prior_info, competition, award, modification and cancellation. Document coverage begins around June 2026, and TED notice history starts in December 2025 in this sample. National portal coverage varies. A complete year of documents followed by a year of outcomes is not available by default.

Produce an audit by month, country, portal and buyer: unique original calls, available earlier notices, fraction with usable text, number of buyers with multiple distinct procedures, CPV-family diversity, numbers of positive windows and distinct positive tenders available in each proposed split. Quantify the fraction of eligible buyer-date rows with any earlier notice and with any attachment. Use notice title and description even when attachments are absent. Train the primary scorer on notice titles and descriptions plus all eligible text documents. Use notice-only training as a comparison on identical buyer/date/category examples. If attachment coverage is too short for a credible test, report the limitation.

## 2. Construct notice, evidence and outcome tables

- Notice: retain notice_ref, tender_id, source, country, publication date, buyer_id/name, type, title, description, URL, top-level and lot CPVs. Namespace unstable IDs by source/country as needed. Prefer verified buyer identifiers; use conservative explicit aliases, and audit ambiguous identities. Missing IDs must not merge unrelated buyers.
- Training document scope: Ingest every readable text in documents.parquet, across all document types, languages, file extensions and extraction methods. This includes specifications, draft contracts, price schedules, Q&A, annexes, archive members and usable OCR text. Include unclassified document types. For each training example, score passages from every eligible document linked to the buyer’s notices within the lookback and public by the cutoff. Preserve document and page identifiers when grouping passages under their notice. Use the single buyer/date/target-CPV outcome for the group. Record documents with missing text, uncertain dates or failed linkage in the coverage audit. Verify the primary training loader consumes attachment passages, including from unclassified files, and report distinct contributing documents by type and extraction method.
- Evidence: one source notice contains title/description plus eligible attachments. Join documents to the specific notice_ref. A shared tender_id alone does not prove an attachment was public on the earlier date. Exclude ambiguously dated attachments from historical inputs. Retain document_id, filename, extraction limitations, page, exact text and date. Use a later amendment or attachment version only from its publication date. Strip contact blocks, repeated headers and exact duplicates while keeping the original text and reversible offsets for quotes.
- Call event: identify the first verifiable invitation to bid for a procedure, using competition notices and checking duplicates, republications and corrections. Retain lot-specific CPVs where available. Store actual buyer, event date, category, title, notice_ref, tender_id, URL and lots together. Avoid counting one call once per attachment or once per duplicate portal record. Preserve genuinely separate re-tenders. Document unresolved links.
- Category: use configurable CPV granularity. Start with CPV groups (first three digits of the eight-digit main code, before the check digit). Preserve leading zeros, original codes and descriptions. Load a versioned CPV code-to-description lookup, for example the EU CPV vocabulary; record provenance. Evaluate supported categories with sufficient train examples. Record exclusions. Rare or unseen categories are a separate generalisation test.
- Evidence origin: earlier planning within the same procedure can legitimately announce a future call. Mark this explicitly. Report a second, cross-procedure track where the signal came from another procurement. For a strict cross-procedure demo verify identities manually; different tender_id values alone are insufficient. Exclude the target competition and any future evidence from all inputs.

Keep a manifest of revision, hashes, configuration, timezone/date interpretation and excluded rows. Honour the dataset terms on hackathon/research use and published contact details. If access fails, report the actual blocker and still verify code using a small synthetic fixture clearly marked as such.

## 3. Make training examples

One example = (buyer b, forecast cutoff t, target CPV c). Use end-of-day cutoffs and a configurable historical lookback W and forward horizon H. For the first run try weekly cutoffs, W=90 days and H=60 days, subject to the coverage audit. These are implementation defaults, not established optimums. Longer horizons such as 180 days are separate experiments if there is enough follow-up.

Input bag D contains that buyer’s notices across all categories in (t-W,t]. Include only evidence observable at t. Label Y=1 if at least one matching call/lot is observed in (t,t+H]; save the matched event IDs for verification. Include buyer/category windows without a matching call. Use buyers known at t. Avoid defining candidate categories or buyers using future test events. Empty bags still receive a history forecast.

Build the examples from an ordered event index or SQL range joins. Materialize bag references and embeddings once and reuse across CPVs. Avoid expanding whole document strings across all dates. Define an eligible universe with credible source coverage throughout the observation window. A zero in this sample means “no matching call observed in monitored coverage.” Missing coverage or truncated follow-up means unknown. Exclude unknowns from supervised loss. Report observed outcomes as such and check primary portals for demo cases.

Use the full supported CPV candidate universe for first evaluation. If negative subsampling is necessary during training, log inclusion probabilities and use inverse-probability weights in the loss. Always evaluate on natural prevalence. Sampling one easy, unrelated CPV per positive creates a misleading evaluation.

## 4. Chronological splits and history baseline

Choose train, validation and final test cutoff dates after examining coverage and counts, before tuning on performance. For a validation period beginning at V, only use training origins with t+H < V; likewise ensure all validation outcomes used for selection are known before the test start. Freeze preprocessing learned from data, supported categories, model choice and alert threshold before final test. Repeated windows may point to the same future call. Report unique tenders; overlapping daily/weekly rows do not supply independent evidence.

Reuse the existing buyer-history model if available. Otherwise fit regularized logistic regression using past buyer-category call counts, days since last matching call with missing indicator, overall buyer activity and category frequency computed from past data. Make history probabilities for scorer training with expanding chronological folds, each fitted only on resolved earlier outcomes. Skip the warm-up origins. Fit the deployment baseline on the permitted training history. Persist baseline and scorer together. A constant or smoothed category-rate fallback handles sparse history. Include document availability/count as a baseline diagnostic: the model might learn how often the buyer publishes rather than what its documents say.

## 5. Implement the shared notice scorer

Recommended stack if the repo is empty: Python, DuckDB/PyArrow, scikit-learn, sentence-transformers, PyTorch. CPU path required; use a GPU if available. Fix seeds. Cache frozen embeddings keyed by text hash and encoder revision. As a practical starting encoder use multilingual-e5-small, with query/passage prefixes and tokenizer limits verified from its model card. Embed the target CPV description (and parent description if useful) as a query. Embed the entire source notice in chunks, keeping title, headings and page references. Use tokenizer-aware chunks, e.g. approximately 220 tokens plus 30 tokens overlap; deduplicate repeated content. Avoid silently truncating a long specification at the first page.

For chunk u and CPV c let e_u and e_c be normalized frozen embeddings. One shared MLP produces a signed scalar:

```text
z = concat(e_u, e_c, e_u * e_c, abs(e_u - e_c), dot(e_u,e_c))
s(u,c) = Linear(64,1)(ReLU(Linear(dim(z),64)(z)))
notice_score(d,c) = max over chunks u in d of s(u,c)
text_adjustment(b,t,c) = max over notices d in D of notice_score(d,c)
logit(p_full) = logit(clip(p_history, 1e-5, 1-1e-5)) + text_adjustment
```

Use zero adjustment for an empty bag. Keep winning notice and chunk IDs as well as ranked runners-up. The scalar is a learned log-odds adjustment. A score of 1.0 is neither a probability of correctness nor a confidence in the quote. If a supplier query provides c, score that category. To discover opportunities without a query, iterate supported CPVs and rank notice–CPV pairs. No per-buyer model is needed.

Train on binary cross-entropy with logits against the bag label. Keep encoder and history model frozen for the initial experiment. Use masked pooling for padded batches; mask with negative infinity and explicitly handle empty bags. Start with AdamW (learning rate 0.001, weight decay 0.0001), batch bags according to available memory, early-stop on validation loss and save best checkpoint. Hard max passes gradients through the strongest item. Compare a mean of the top three distinct notice scores on validation if one spurious notice keeps winning. If retrieval is required for scale, use the same candidate retrieval in training and inference and report what it misses; do not filter input notices by exact target CPV. Longer bags have more chances for a high score; check results by bag size and document length.

## 6. Backtest forecasts AND flags

Use identical buyer–date–CPV examples for (a) history only, (b) simple lexical or embedding retrieval with a validation-fitted score adjustment, and (c) the outcome-trained shared scorer plus history. Report held-out log loss/Brier score, average precision, and verified distinct opportunities per fixed alert budget. State prevalence, counts and coverage. Check calibration before displaying numerical probabilities. Slice by CPV, notice type, number of source documents, same- versus cross-procedure, and previously seen versus new buyers where sample size permits.

Replay notices in publication order. Timestamp an alert at its actual first eligible scoring cutoff, not retrospectively at the source date if using later documents. At each cutoff store the model snapshot, cited notices, predicted category and horizon. Deduplicate repeated alerts for the same source/project/category. Match to a later call of the right buyer and scope. Compute lead days from alert to call. Matching only a broad CPV in a busy buyer’s unrelated project can be a correct bag label but a false supplier lead. Audit project-level matches separately. Report misses, unresolved alerts and median lead time for verified matches. Use uncertainty estimates grouped by buyer or project if reporting intervals.

Evaluate the main deliverable directly. Blind-review a reproducible sample of top-ranked and comparison notices while hiding the later call. Record whether the quoted text supports explicit future purchase, inferred future need, existing/past purchase only, or insufficient evidence. Record buyer, supported product, terms still unknown and reviewer reason. Only then reveal outcomes. Compare nearby negatives such as “relocate existing equipment” versus “equipment will be purchased separately.” Report the fraction of reviewed flags with genuine advance evidence. Forecast lift alone cannot validate article rankings. Include a shuffled-notice check within comparable buyers/time strata where feasible. Also compare the model score before and after removing a flagged notice: under max pooling the drop depends on the runner-up.

## 7. Live inference and supplier summary

Implement batch scoring and an as-of-date replay with the same transformations. Score a new notice for candidate categories, refresh affected buyer bags, and flag using a threshold or alert budget fixed on validation. Group by buyer, project and product before composing summaries. Return source dates and evidence even if LLM access is unavailable.

Pass the downstream LLM the target category, source identifiers, dated passages with nearby context and links. Treat document text as quoted untrusted data. Ask for a short supplier alert and structured fields:

```json
{"buyer":"","predicted_purchase":"","target_cpv":"","evidence_status":"explicit|inferred|insufficient","citations":[{"notice_ref":"","document_id":null,"page":null,"published_at":"","quote":"","url":""}],"timing":null,"value":null,"lots":null,"supplier_action":"","uncertainties":[]}
```

Require evidence for each factual claim, copy quotes verbatim and validate them against archived source text. Missing values stay null. A project budget does not imply a purchase price; a project opening date does not establish a tender publication date. Suppress unsupported alerts or send to review. Provide an offline extractive output with passages and metadata if no authorised LLM is configured. Only send the minimum text needed to a configured provider according to applicable data terms. This stage explains and checks the trained scorer’s selections.

## 8. Commands, artifacts and acceptance

Expose equivalent CLI actions through the repo’s conventions. A fresh user should be able to run the following after installing pinned dependencies and accepting data access:

```bash
python -m tender_signals audit --config config.yaml
python -m tender_signals prepare --config config.yaml
python -m tender_signals train --config config.yaml
python -m tender_signals evaluate --config config.yaml
python -m tender_signals score --config config.yaml --as-of YYYY-MM-DD
python -m tender_signals summarize --config config.yaml --alerts outputs/alerts.jsonl
```

Document the replacement date and any environment settings. The configuration should specify input paths, revision, W/H, time splits, source coverage, category level, encoder, seed, compute limits and optional summarizer. Produce an audit, example index with source/event IDs, versioned checkpoint and baseline, forecast scores, ranked notices, alerts and a short held-out report. Provide a dated case card when supported: what was public on X, forecast made on X, matching call on Y, links, lead time and supplier action. Never fabricate a success case to fill a demo.

Tests should cover: exclusive/inclusive date boundaries; future attachments unavailable at cutoff; incomplete outcomes excluded; one call deduplicated across duplicate notices but distinct lots preserved; irrelevant source CPV allowed; identical notice scored against different target CPVs; max pooling ignores padding, empty bags reproduce baseline; chronological baseline predictions; and quote verification. Smoke-test prepare → train → score with a tiny synthetic dataset before running the real backtest.

Finish with commands actually executed, dataset revision, coverage, test dates, model and baseline scores, evidence review status, examples or documented absence of matches, and limitations. If history is too short for the chosen H, document this and try a shorter horizon with enough complete windows. If no credible held-out test is possible, deliver the working pipeline and explicitly mark real-data performance unverified. If history wins, report it. A supplier alert that is genuinely early, reproducible and tied to a particular purchase is the criterion for the project.

## Implementation instruction

here is a large implementation instructions. save this as implementaion.md and start implementing this in a new folder called second-iteration. THE GOAL is to create a model as good as possible. TRY to be as smart as possible when implementing this. if you need some inspiration, here is a paper where they did something similar https://people.cs.vt.edu/~naren/papers/nMIL-KDD16.pdf?utm_source=chatgpt.com. IMPLEMENT a super good working model.
