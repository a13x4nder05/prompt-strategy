# Early tender signals pilot results

## Run and scope

The pilot used the approved Viran/Hugging Face Parquets copied into project
revision `6b3ab3c884b2c0cc4edfda9063303bcdc878edc1`. The upstream gated
repository revision is unavailable for that local copy. Both byte-level input
hashes and the CPV vocabulary hash are recorded in the
[manifest](outputs/manifest.json). The offline encoder was multilingual
E5-small at revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`. No hosted
LLM was used.

An initial 90-day lookback and 60-day horizon gave zero eligible dated
attachments on the tested purged schedule. A 90/30 audit also put the dated
attachments outside training. Before model fitting, the attachment-aware
pilot was set to a 60-day lookback, a 14-day outcome horizon, and weekly
origins. The source/country coverage rule measures observed sample activity.
Later months can have missing national/portal coverage, so these are observed
sample labels.

| Split | Forecast dates | Buyer-dates | Positive windows | Distinct positive tenders | Earlier text attachment present |
|---|---|---:|---:|---:|---:|
| Train | Feb 14–Aug 29, 2026 | 38,741 | 3,490 | 1,028 | 0.60% |
| Validation | Sep 19 and 26, 2026 | 4,658 | 408 | 143 | 1.95% |
| Test | Oct 17, 24 and 31, 2026 | 6,131 | 196 | 77 | 0.88% |

The test contains 515,004 buyer-date-category rows over 84 CPV groups, with
0.0381% positive. The last outcome date is November 14. Repeated windows can
point to the same tender. The [coverage audit](outputs/audit.json) includes
the active cohorts, date coverage and source/buyer counts.

## Forecast quality

| Model | Log loss | Brier | Average precision |
|---|---:|---:|---:|
| Buyer history | 0.00335160 | 0.00038994 | **0.01015** |
| History with notice and attachment availability | 0.00337539 | 0.00039096 | 0.00878 |
| E5 cosine retrieval with validation adjustment | 0.00331075 | 0.00038796 | 0.01010 |
| Shared E5 scorer, notice text and eligible attachments | 0.00320660 | 0.00038594 | 0.00960 |
| Shared E5 scorer, notice text only | 0.00320508 | 0.00038575 | 0.00960 |
| Shared E5 scorer, shuffled evidence bags | 0.00318978 | 0.00038530 | 0.00988 |
| Always zero | — | 0.00038058 | — |

The all-text scorer improved log loss by 4.3% over history. Ranking got
slightly worse, and shuffled evidence achieved lower log loss than the
real assignments. These results give no reliable evidence that the model
learned which passage anticipated a particular call. Calibration, individual
origins, CPV and bag-size slices, and transfer into 142 low-support groups
are available in the [evaluation output](outputs/evaluation.json). A real
word/character hashing comparison reached log loss 0.00321236 and AP 0.00980
on the same test rows.

## What the scorer saw

Of 55,393 attachments, 51,246 had uncertain public availability under the
implemented proof rules and 3,385 lacked a dated linked notice. Of the 762
eligible versions, the encoder produced usable passages for 761. It encoded
116,223 passage references, including 47,080 attachment passage references.
Semantic retrieval admitted material from 241 distinct attachments and
1,068 distinct attachment chunks into the scored training candidates.
The attachment-present test slice contains 4,536 rows and two positive
windows, too few to estimate incremental attachment benefit credibly.
The test had seven positive windows with a dated earlier notice carrying
the same procedure ID, all retained by retrieval. The audit does not infer
project equivalence from unmatched cross-portal IDs.

## Alert and evidence quality

At a fixed budget of 45 research alerts, the E5 scorer had three generic
buyer/category outcome matches. The retrieval and history baselines each
had four. None of the scorer's three cited excerpts demonstrated a later
purchase. One pointed to equipment for a different lot type in a similarly
named laboratory programme, one paired laboratory equipment with a water
neutralisation procurement, and one quoted the original medical-oxygen
competition without advance notice of its later rerun. The
separate cue-screened queue had three generic matches across two later
tenders, all for products different from the cited purchasing intent.
There were zero verified model-timed project matches.

One reviewer classified 36 passages before revealing the outcome key.
Both raw E5 MIL and cosine retrieval had **0/12** passages supporting a
specific future purchase. The exploratory advance-cue queue had **2/12**
inferred flags, both from the **same** HUS eye-brachytherapy RFI. The hash
comparison's cue queue separately surfaced a nurse-call system with
explicit planned procurement. These findings demonstrate source relevance
in a review queue, with no confirmed later call in the 14-day window.
[Blind-review summary](outputs/evidence-review-summary.json) ·
[Dated examples and source links](case-cards.md)

The validation policy emitted zero production-policy alerts in the test
or on the November 26 replay. That replay scored 159,600 buyer-category
pairs. The separately labelled [supplier review queue](outputs/supplier-alert-review-queue.jsonl)
shows the extractive result over the exploratory flags, with archived quote
offsets and null commercial terms. The reviewed examples are the useful
outputs from this snapshot. The scores and alerts remain research artifacts.

## Execution

The following commands ran in `second-iteration` with the local pinned
dependencies and CPU E5 model configured. The synthetic smoke suite ran
before the real model fit and covered chronology, duplicate calls, CPV
conditioning, pooling, attachment ingestion, quote checks and refreshed
as-of scoring.

```sh
python -m unittest discover -s tests -v
python -m tender_signals audit --config config.yaml
python -m tender_signals prepare --config config.yaml
python -m tender_signals train --config config.yaml
python -m tender_signals evaluate --config config.yaml
python -m tender_signals score --config config.yaml --as-of 2026-11-26
python -m tender_signals summarize --config config.yaml --alerts outputs/alerts.jsonl
python -m tender_signals summarize --config config.yaml \
  --alerts outputs/alerts-exploratory_advance_cue_queue.jsonl \
  --output outputs/supplier-alert-review-queue.jsonl
python -m tender_signals.review --artifacts outputs --judgments outputs/review-judgments.jsonl
```
