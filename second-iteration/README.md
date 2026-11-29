# Early tender signals

The pipeline ranks dated evidence for a public buyer and a target CPV group. The
forecast learns from subsequent competition notices. The supplier draft cites
the winning earlier passage and stays in review until someone confirms that it
supports a future purchase. Training and evaluation run locally without an LLM.

The original implementation brief is in [implementaion.md](implementaion.md).
The [held-out results](RESULTS.md) and [dated case cards](case-cards.md)
record what the real-data run found.
This implementation adapts the nested instance pooling in
[Ning et al.](https://arxiv.org/abs/1602.08033). It uses the repository's existing
Viran Parquet conventions and CPV normalization. The new history estimator
predicts a binary buyer/category outcome over a configurable horizon.

## Local setup

Install the pinned dependencies in a Python environment that supports them.
The run used Python 3.14.8 and ONNX Runtime's CPU execution provider.

```sh
cd second-iteration
python -m pip install -r requirements.txt
```

The supplied `config.yaml` points to the approved local Viran notice file and to
the matching attachment payload in `/tmp`. Update those paths if you move them.
The two Parquet hashes pin the contents of the snapshot copied into the repo at
`6b3ab3c884b2c0cc4edfda9063303bcdc878edc1`. The upstream Hugging Face commit
is unknown for this copy. The input files do not need to be added to Git.

For a different snapshot, first accept the
[Viran dataset terms](https://huggingface.co/datasets/viran-ai/win-before-the-tender-drops).
Use the standard Hugging Face client and a read token. Record the exact dataset
revision and the actual input hashes in the config.

```sh
hf auth login
hf download viran-ai/win-before-the-tender-drops --repo-type dataset \
  --revision YOUR_DATASET_REVISION --local-dir data/raw/viran
```

Download the public `onnx/model_qint8_avx512_vnni.onnx` and `tokenizer.json`
from [multilingual E5 small at revision 614241f](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3).
Save the ONNX file as `model.onnx` in `encoder.directory`. Use a compatible
ONNX variant on CPUs without the selected quantized kernel support. The run
used these fingerprints:

- ONNX SHA-256 `dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88`
- Tokenizer SHA-256 `0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39`

The versioned English vocabulary was extracted from the
[TED CPV code list](https://docs.ted.europa.eu/eforms/latest/reference/code-lists/cpv.html)
under Regulation (EC) No 213/2008. It is independent of the Viran data.

## Run

```sh
python -m unittest discover -s tests -v
python -m tender_signals audit --config config.yaml
python -m tender_signals prepare --config config.yaml
python -m tender_signals train --config config.yaml
python -m tender_signals evaluate --config config.yaml
python -m tender_signals score --config config.yaml --as-of 2026-11-26
python -m tender_signals summarize --config config.yaml --alerts outputs/alerts.jsonl
```

For local replay use an as-of date after validation outcomes have resolved and
inside the snapshot coverage. Use `--category 331` to return a single CPV group.
Use `score --refresh-config NEW_CONFIG --as-of
YYYY-MM-DD` for a newer approved snapshot. This retains the model and supported
CPVs and writes a new as-of artifact directory. For quotes from that replay,
pass its directory via `summarize --artifact-dir`. No network call is needed
for summaries by default. The optional OpenAI summarizer requires the SDK,
`alerts.openai_model`, `OPENAI_API_KEY`, and `--with-provider`. It sends one
dated passage per draft. Drafts stay in review, and quotes are checked against
the original source range. Timing, value, and lots are left unset.

## Dates, attachment eligibility, and retrieval

- Dates are interpreted as UTC dates. A bag includes records in `(t-W,t]`.
  Outcomes must be observed in `(t,t+H]`. A publication date after the cutoff,
  truncated follow-up, or a source/country coverage gap disqualifies that row.
- The snapshot lacks a general attachment release date. The code admits a dated
  external `document_availability` CSV or a unique matching Belgian portal
  workspace version with explicit activation metadata and no redaction.
  The CSV format is `document_id,notice_ref,available_at,source_url`.
  A shared procedure ID, document creation date, or exact notice link alone
  does not establish when the attachment was public. Workspace activation is
  still source metadata. Verify the primary portal for any case card.
- The cohort gate requires observed original calls throughout the months
  intersecting the lookback and follow-up. This is a conservative sample-based
  proxy for coverage. A zero means no matching call was recorded in that
  cohort, and the data cannot establish complete market coverage.
- Buyers are keyed by source, country and identifier. An optional
  `source_buyer,canonical_buyer` CSV accepts reviewed aliases. Unresolved IDs
  and ambiguous cross-portal links reduce observed recall. Duplicate competition
  rows for the same declared procedure are collapsed. Lot CPVs remain in the
  outcome table.
- End-of-day validation and test splits are separated by an outcome embargo.
  Training uses every positive plus uniform sampled negatives with inverse
  sampling weights. Evaluation uses every supported CPV for each covered buyer.
- A 90-day lookback and 60-day horizon produced zero assigned dated versions
  in the purged training, validation, or test windows used in the initial
  coverage audit. The main pilot uses a 60-day lookback and 14-day horizon.
- E5 encodes all eligible passages with overlapped, tokenizer-bounded chunks,
  and SQLite caches exact texts by encoder revision. Retrieval searches across
  CPVs. It selects one passage per notice and four notices per bag for the
  shared scorer, so a passage missed by that retrieval stage cannot win.
  The winning passage and runner-up are archived with exact source offsets.
- The diagnostic shuffle swaps evidence within origin, portal/country and bag
  size bins. The independent foreground task is whether the cited text
  supports a future purchase. A bag-level match can be an unrelated project.
  The evaluation also exports a separately labelled exploratory queue that
  restricts candidate passages to advance language or a planning notice.

## Evidence review

Complete `outputs/review-blind.jsonl` in a separate judgments file before
consulting the outcome key. Mark each item `explicit`, `inferred`, `existing`,
or `insufficient` and provide a reason. Record any supported product and
unresolved terms. Then join the judgments to the frozen outcome key:

```sh
python -m tender_signals.review --artifacts outputs --judgments outputs/review-judgments.jsonl
```

The review report lists candidates for external project verification. A
different procedure identifier and a similar CPV remain weak linkage evidence.

Outputs containing notice text or buyer-level evidence stay in the ignored
`outputs/` directory. The model never needs procurement officers' contact details.

## Train the linked-notice models

From the repository root, run:

```sh
./second-iteration/train-linked.sh
```

The launcher uses the prepared panel and frozen E5 embeddings from the first
pilot. It reuses their cache and only embeds missing CPV query descriptions.
It works offline with the local encoder files and Python dependencies. The
launcher uses `.venv/bin/python` when available, or the current Python.
Set `TENDER_SIGNALS_PYTHON` to choose another interpreter. If the panel or
encoder artifacts are absent, run the existing `prepare` command first.

The v2 ranker uses up to 180 days of lead time for training links whose
outcome was recorded before 15 July 2026. Links require the same buyer and
either the dataset procedure ID or a shared official procedure UUID. It uses
nearby same-buyer notices, weaker same-cohort comparisons for the same CPV,
and alternate targets for the same notice. An alternate target was absent
from the observed lead and call CPVs. These comparisons are weak labels.
Weights retain less influence for procedures supported only by weaker
comparisons. The ranker can score a CPV absent from the source notice. The timing model is separate and estimates cumulative probabilities of
a recorded same-procedure call by 30, 60 and 90 days for planning notices
that list the target group. It uses completed risk intervals and shares
weight across the CPVs on each notice so highly tagged tenders contribute
less repeatedly. Timing for cross-project evidence is left unknown.

The command writes the checkpoint, training manifest, paired examples,
timing risk intervals and reserved anchors under `outputs/linked-v2/`.
It preserves the v1 checkpoint and stops after training.
Holdout anchors must have 90 days of sample coverage. Procedures used in
training are excluded. Change the predeclared cutoff by editing
`linked.fit_before` before training.

Evaluate the frozen checkpoint without retraining it:

```sh
cd second-iteration
python -m tender_signals.evaluate_linked --config config.yaml
```

This writes `outputs/linked-v2/heldout-evaluation.json` and the row-level
held-out predictions. It limits labels to the reserved 90-day follow-up and
reports evidence ranking by comparison type, plus procedure-weighted timing
Brier scores against a training-rate baseline. The linked examples are weak
procedure-ID supervision, and this small holdout is not a verified supplier
alert evaluation.

For later evidence review, the separate command
`python -m tender_signals.linked review-queue --config config.yaml --budget 20`
generates blinded cross-CPV candidates from the linked ranker and cosine
retrieval. Both methods use the same reserved anchors and evidence filter. Outside
planning notices, the cited passage needs language indicating a separate
purchase before it can enter the queue. A candidate needs
manual checks of the passage and the later buyer/project match before it
counts as a verified cross-procedure opportunity. The training script does
not run this command or score held-out results.

## Forecast tenders after a device award

From this directory, run:

```sh
python -m tender_signals.device_follow_on --audit-horizons
```

The command reads the provided Viran notices Parquet. It needs no document
download or text encoder. Pass `--notices PATH` to use another copy of the
snapshot. The default target is a new competition within 60 days of the public
award date, for the same buyer and a candidate follow-on category. Named
winning lots identify imaging equipment, endoscopes, infusion pumps, dialysis
machines, and clinical analysers. Candidates include reagents, dialysis and
infusion supplies, imaging support, and equipment service. The CPV rules
live in `tender_signals/device_follow_on.py`.

Training compares two regularized logistic regressions. Both learn from
recent calls, award activity, season, and candidate category. The second
also uses the awarded device family and whether it commonly pairs with that
category under the explicit rules. Training outcomes must resolve before
the held-out award period. The same procedure and categories already
listed in the original purchase scope are excluded. Portal and country
activity is a coverage proxy. A zero means no matching call was observed.

The output directory `outputs/device-follow-on/` contains `summary.json`,
`observed-category-matches.jsonl`, `heldout-predictions.jsonl`, and a
`model.joblib` when fitting is possible. The optional horizon audit counts
examples at 30, 60, 90, 120 and 180 days. Category matches identify leads for
review. They require a model, platform, facility or other source link to
establish that a later procurement actually follows from the earlier award.

### TED backtest

From the repository root, run:

```sh
PYTHONPATH=second-iteration python -m tender_signals.ted_device_follow_on --fetch
```

The TED version uses the same models and 60-day forecast horizon. It fetches
the selected device and follow-on CPVs from the public TED Search API for
January 2024 through November 26, 2026, including reagent and service codes
outside the repo's original CPV 331 collection. It caches each completed month
and its hash under `outputs/device-follow-on-ted/`. Omit `--fetch` to train again
from the cache. The default holdout starts January 2026. The script excludes
marked amendments and deduplicates competition notices by procedure identifier
where present. Buyer matching uses country and normalized buyer name.

TED Search returns flattened CPVs. The script retains awards with an observed
winner, one device family, and at most one reported result lot. It reports
results both across all categories and for the device-specific subset with
generic equipment service removed. The outcome is a later same-buyer
competition in that category. Confirm compatibility or shared facility
separately before calling any match a verified follow-on purchase.

### Forecast tender timing around contract expiry

From the repository root, run:

```sh
PYTHONPATH=second-iteration python -m tender_signals.ted_expiry
```

The script reads the repo's TED medtech history with known amendments removed
and joins explicit end dates from the raw TED award files. It requires a named
winner and a single four-digit CPV group, and uses only awards published before
the forecast starts. Forecasts cover buyer and category pairs with a known
end date between 90 days before and 365 days after the forecast starts.

The two models predict the first new call in six consecutive 30-day bins,
plus the probability of no call within 180 days. They use the same cohort and
past tender features. The second model also sees proximity to scheduled
end dates. A category match can come from a purchase unrelated to the
expiring contract, so this is a buyer and category forecast rather than a
contract renewal label.

The 2026 backtest excludes training windows with outcomes still unresolved
at the test start. The deployment model is then refit on all resolved windows.
Under `outputs/ted-expiry/`, see `summary.json`, `model.joblib`,
`heldout-predictions.parquet` and `latest-forecast.parquet`. Days 1–30 start
on the row's forecast date. Use `--help` for configurable paths and dates.

### Forecast a tender using its announced publication date

From the repository root, train on public TED data:

```sh
PYTHONPATH=second-iteration python -m tender_signals.ted_planned_dates --fetch
```

The script retrieves PIN-only notices with a stated date (BT-127) and joins
them to later competition notices that explicitly reference them (BT-125).
It excludes marked amendments and keeps one earliest linked competition per
procedure. The model estimates the historical delay distribution by buyer
country and announced lead time, with small groups drawn toward a common
lead-time distribution. A chronological validation split picks the point
forecast from the stated date, a global median correction, and the
country/lead-time correction. The output includes a central 80% window.

The later 2026 holdout measures timing for observed linked calls within
120 days after the stated date. It does not estimate the chance of a call
occurring. Results for the medtech subset are reported separately. The
checkpoint, dated predictions, source hashes and cached notices are saved
under `outputs/ted-planned-dates/`. Omit `--fetch` to reuse the cache.

```sh
PYTHONPATH=second-iteration python -m tender_signals.ted_planned_dates \
  --predict 2026-12-01 2027-02-15 FIN
```
