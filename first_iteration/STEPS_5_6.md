# Whiteboard steps 5 and 6: the output graph and the predicted call

*Built 29 Nov 2026 on top of the reviewed iteration 1 ([REVIEW.md](REVIEW.md)). Cutoff 1 Dec 2026. Guesses are marked **(guess)**.*

The whiteboard ("Tender Foresight Pipeline") ends with two steps:

- **Step 5, build the output with TenderKG.** Write everything into a knowledge graph, so each company sees its predicted tenders, why they were predicted, and who else is likely to bid. Output: a feed per company with tender, window, probability, competitors and evidence links.
- **Step 6, predict the call.** Draft what the coming call will most likely ask for: lots, technical requirements, award criteria weights, selection criteria, value range, timeline, with a source for each line.

Both are built, evaluated and browsable in the [React dashboard](dashboard/README.md):

```bash
python run.py pull_ted_calls 202311 202611 3
```

```bash
python run.py build_graph
```

```bash
python run.py build_briefs
```

```bash
python run.py dashboard_data
```

`build_graph` and `build_briefs` are part of the `models` group (after `match_suppliers`), and `dashboard_data` (the dashboard's JSON) of `pages`. The pull takes about an hour and is not part of `all`. Its raw files are committed gzipped (`data_raw/ted_calls/*.jsonl.gz`, 169 MB instead of 2.7 GB, because two plain months exceed GitHub's 100 MB limit). `build_briefs` reads them directly, or the parsed copy `data/ted_calls.parquet` when it is newer.

## The short answer

- **Every predicted tender now carries its reasons and the notices behind them.**
  - **The graph:** 9,838 predicted tenders, 11,129 companies and 2,837 buyers, linked by 35,269 signals to 37,484 notices (TED and the challenge data's national portals).
  - **Evidence:** 99.98% of the actionable deals (types 1–3) have at least one signal with a link to the notice it was read from.
  - **The feed per company:** 10,191 companies, 111,833 rows. Each row is a tender the company is not the incumbent of, or its own renewal. It gives the window, the chance of a call, the company's fit, the top 3 competitors and the evidence.
- **The call can be drafted before it is published, and the buyer's own history is what makes it work.** Backtest: 12,000 calls published Sep 2025 – Nov 2026, each drafted from what was public at least 6 months before.

  | Field (the brief is right when…) | Brief, buyer has earlier calls in the group (8,946) | Country × group baseline | Brief, no earlier calls (3,054) |
  |---|---|---|---|
  | Lowest price only, or not | **81%** | 72% | 76% (= baseline) |
  | Price weight within 10 points | **76%** | 59% | 50% |
  | A quality criterion it names is used | **53%** | 30% | 35% |
  | Contract duration within 25% | **57%** | 45% | 41% |
  | Tender deadline within 7 days | **62%** | 57% | 61% |
  | Lots in the same bucket (1, 2–5, 6–20, >20) | **47%** | 42% | 44% |
  | Framework or not | **91%** | 88% | 86% |
  | Selection criteria types (Jaccard) | **0.74** | 0.72 | 0.71 |
  | Value within a factor of 2 | **42%** | 38% | 41% |
  | Title and lot titles (TF-IDF cosine) | **0.19** | 0.06 | 0.06 |
  | A predicted 8-digit CPV among the call's | 71% | **73%** | 67% |
  | Procedure type | 98% | 98% | 95% |

  - **Where the buyer has called in the group before, the brief beats the obvious prior on 10 of 12 fields.** It ties on procedure type and loses slightly on CPV codes. Price-quality weights, quality criteria, duration and wording are the clearest gains.
  - **Where it has not (deal types 2 and 3), the brief is the country prior and nothing better.** "Similar calls in the graph" were tested as a level between the buyer and the country: the 5 buyers in the same country whose suppliers in the group overlap most. They did not beat the country level on validation, and slightly lost on test, so validation dropped them.
- **A PIN or market consultation helps where it states something.** For the 1,152 test calls with a PIN by the same buyer in the group 1–12 months before:
  - the actual value falls inside the predicted range 58% of the time against 47% without the PIN;
  - lots are right 57% against 55%;
  - title similarity is 0.17 against 0.15.

  Its CPV codes are worse than the buyer's own (backtest), so the brief keeps those.
- **eForms re-versions, measured exactly.** TED's procedure identifier groups the 92,660 eForms medtech call notices into 62,530 procedures: 32.5% are re-versions. This matches the review's 32–39% from its title heuristic.
- **Documents add requirements for a few buyers.** The challenge documents (from about June 2026) cover 2,123 tender × group rows with medtech documents:
  - 34% cite MDR 2017/745 and 9% IVDR 2017/746;
  - 38% state a warranty (median 24 months);
  - 53% ask for training, 40% for installation, 3% for trade-in.

  Only 7% of the 2027 briefs have documents from their own buyer and group. The rest get the group's shares as context.

**What this means (guess):** the brief is most useful exactly where step 2 is strongest, on buyers with a history in the group: deal type 1 and the probable pairs. For deal types 2 and 3 it is a country template; the first real call text, a PIN, or the buyer's documents are what would improve it.

## Step 5: the graph

`pipeline/graph.py` (`python run.py build_graph`, about 1.5 minutes).

**Schema.** TenderKG (Mokhtari et al. 2026, arXiv 2608.14066) has 12 entity types: Company, Tender, Lot, CPV, NAF, Contract Type, Legal Form, Staffing Range, Department, Region, City, Amount. Buyers are Companies in a buyer role. The paper gives no relation list in its text, no export format and no benchmark protocol or numbers. So the schema keeps TenderKG's node types where our data has them, and adds what a prediction needs:

| Node | Count | What |
|---|---|---|
| PredictedTender | 9,838 | Every step-3 pair with p12 ≥ 0.3, plus the deals of types 2 and 3 |
| Buyer | 2,837 | TED buyers (TenderKG: Company in the buyer role) |
| Company | 11,129 | Suppliers from steps 3 and 4, with an EUDAMED-registered flag |
| Signal | 35,269 | One per tender and reason: contract end, buying cycle, PIN, modifications, direct award, imaging cycle, EU funds, season, central framework, last award, national PIN or call, new category, new buyer, pre-medtech |
| Notice | 37,484 | The evidence, each with its URL (TED, or the national portal in the challenge data) |
| Context | 124 | Country priors: COCIR CT, MRI and linac age; RRF health projects (and 27 RRF project pages that name a graph buyer) |
| CPV, Region | 12, 283 | 4-digit groups under CPV 33; NUTS2 and country |
| CallBrief, Amount | added by step 6 | The brief, and TenderKG's amount ranges (plus two above €1M) |

Edges: `ISSUES` (buyer → tender), `TRIGGERED_BY` (tender → signal), `EVIDENCED_BY` (signal → notice), `INCUMBENT_OF`, `LIKELY_WINS` (step 3, top 10), `RELEVANT_TO` (step 4), `BOUGHT_FROM` (buyer → company, TED + OpenTender history), `HAS_CONTEXT`, `FUNDED_BY`, `IN_CPV`, `SUBCLASS_OF`, `LOCATED_IN`, `HAS_BRIEF`, `HAS_AMOUNT`.

**No new model.** TenderKG offers no benchmark to run, and step 5 only assembles. Its accuracy is that of steps 2–4, so it is checked for traceability instead:

- 99.99% of tenders have a signal;
- 99.95% have an evidence URL;
- median 4 signals per tender;
- 99.97% of company-feed rows have competitors.

**Outputs (`results/step5/`):**

- `graph_nodes.parquet` and `graph_edges.parquet`: id, label or type, name, attributes as JSON.
- `neo4j/`: the same as Neo4j bulk-import CSVs, with the command in `IMPORT.txt`.
- `step5_tenders_2027.csv`: one row per tender, with signals, evidence URLs, likely bidders (step 4), likely winners (step 3) and context.
- `step5_company_feed_2027.csv`: the feed per company, with competitors and the step-6 brief summary and confidence. Signals, evidence URLs and context are per tender: join `step5_tenders_2027.csv` on `tender_id`.
- `step5_summary.json`.

## Step 6: the predicted call

`pipeline/brief.py` (`python run.py build_briefs`, about 4 minutes; `pull_ted_calls` first).

1. **Call content.** `pull_ted_calls` keeps 36 eForms fields of every medtech call and PIN since Nov 2023, which the buyer pull did not:
   - lots: identifier, title, description, CPV, estimated value;
   - award criteria: type, name, weight;
   - selection criteria: type and description;
   - tender deadline, procedure, framework, renewals, duration, SME suitability, green criteria, options;
   - the procedure identifier and notice version.

   A procedure is one call. It is dated by its first publication and described by its latest version.
2. **Retrieval.** Each field comes from the first level with a call that carries it: the buyer's own calls in the group (last 5), then the country's calls in the group (last 30), then Europe's (last 30).
   - Validation (calls Mar–Aug 2025) chose how many own calls are enough: one. It also chose to drop the graph-peers level.
   - A PIN by the buyer in the group in the last 12 months overrides history for its lots, lot titles and value. Its value range is widened to cover the history's.
3. **Extraction.**
   - Categorical fields take the most common value: procedure, framework, price-only, SME lots, and the set of selection criteria types.
   - Numbers take the median: lots, duration, deadline, price weight.
   - The value takes the median, with a range of min to max (own calls) or the interquartile range (country, Europe). It is converted to EUR at fixed 2025 rates **(guess: within about 5%)**.
   - CPVs and quality criteria take the most frequent members. Lot titles come from the closest call.
   - Selection criteria in eForms' new detailed codes (`slc-abil-ref-supply` …) are mapped to the three classic classes for scoring. The brief shows them in words ("references of similar supplies", "ISO 9001 / 13485 certificate").
4. **Documents.** Challenge documents are read for MDR/IVDR citations, warranty months (a multilingual pattern), trade-in, training and installation. They are used per buyer and group where the buyer is in the sample, and as group shares otherwise. MDR legacy deadlines (Regulation 2023/607) are added as context.
5. **Drafting.** A template writes each line with its sources: TED publication numbers, PIN, documents. This stands in for the board's LLM, as step 4's features stand in for its agents: no LLM key was available, and nothing in a brief is generated without a source. The structured briefs (`step6_briefs_2027.jsonl`) are the input an LLM would rewrite into prose.
6. **Confidence.** High when 4 or more of the core lines (procedure, lots, award, selection, value, contract) come from the buyer or its PIN; medium for 2–3; low otherwise.
   - 2027: 7,846 high, 907 medium, 589 low, of 9,342 briefs. Pre-medtech leads have no group, so they get no brief.
   - 5.9% have a PIN; 7.0% have the buyer's own documents.

**Example** (Region Syddanmark, 3319, p = 0.98, abridged):

> - Expected publication 2027-03 to 2027-09; tenders due about 29 days after publication.
> - Announced in a PIN of 2026-07: "Høring på Infusions- og Sprøjtepumper" [PIN 493781-2026].
> - Open procedure, not a framework. About 1 lot. Price 40 / quality 60; quality criteria such as Kvalitet, Miljø [the buyer's calls 793482-2026, 760416-2026, 666934-2026].
> - Selection: economic and financial standing; technical and professional ability (references of similar supplies, financial ratio, average yearly turnover) [calls in this group in DK].
> - Estimated value about €7.0M; contract about 84 months; lots suitable for SMEs.

**Outputs (`results/step6/`):**

- `step6_briefs_2027.jsonl`: structured, each line with level and sources.
- `step6_briefs_2027.csv`: one column per line, plus `brief_text` and all source URLs.
- `step6_backtest.csv`: block × method × subset × field.
- `step6_summary.json`.

Step 6 also adds CallBrief and Amount nodes to the step-5 graph, and the brief summary to the company feed.

**Evaluation schemes.**
- asis: validation on calls Mar–Aug 2025, test from Sep 2025.
- 70_15_15: `common.chrono_blocks` over call dates with a 6-month purge (validation Nov 2025 – Jan 2026, test Aug – Nov 2026, 9,328 calls). Results in `results/split_70_15_15/step6/`.

The schemes agree. Validation makes the same choices under 70_15_15 (one own call is enough, no peers). For calls whose buyer has history, against the country baseline:

| Field | 70_15_15 brief | baseline |
|---|---|---|
| Lowest price only | 81% | 69% |
| Price weight within 10 | 75% | 58% |
| Quality criterion used | 53% | 29% |
| Duration within 25% | 56% | 44% |
| Title text | 0.19 | 0.06 |
| CPV codes | 71% | 72% |

With a PIN, the actual value falls inside the range 53% of the time against 45% without it.

The brief has no fitted model; validation only picks the fallback settings.

## Caveats

- **Two step-5 output quirks, found while building the dashboard (29 Nov 2026), worked around in `pipeline/dashboard.py` and not yet fixed in `graph.py`:**
  - **`step5_company_feed_2027.csv` repeats rows.** The 119 tenders of type "1 open renewal + 3 new buyer" are listed once per deal type, so 3,243 of the 111,833 rows are company × tender pairs already in the feed (the same relevance in all but 25 pairs). The dashboard keeps one row per company, tender and role (108,590 rows). Anyone summing the CSV per company, such as expected wins, should drop the repeats first.
  - **The `signals` column cannot be split back into signals.** It joins the signal texts with "; ", and 1,090 texts contain "; " themselves: 925 "central purchasing body active in this group" lists and 165 new-category texts ("buyer active in 6 other groups, never this one; basket score 0.69; …"). Splitting on "; " therefore misaligns texts and `signal_kinds` for 1,090 tenders. The dashboard reads one text per kind from the graph's Signal nodes (`S|<tender_id>|<kind>`) instead.
  - **`expected_value` means two things in the company feed.** It is `p_call_12m × relevance` for opportunities, but `graph.py` fills it with `p_call_12m` for the company's own renewals (which have no relevance). Summed over all rows it overstates expected wins (220 instead of a few for a large supplier); the dashboard sums opportunities only.
- **Call content exists only in eForms (from Nov 2023).** A buyer whose last call in the group predates it gets a country template. History is 2–3 years at most.
- **The country baseline is a strong prior.** Procedure type (97%) and SME lots (93–95%) are almost always the country's habit, so those lines tell a supplier little.
- **Values stay hard.** Within a factor of 2 only about 4 times in 10. Estimated values are often framework ceilings or missing (46% of calls state one).
- **Quality criterion names are free text in the buyer's language.** A match needs the same wording, so 53% is a lower bound on how often the criterion is right.
- **Lot titles come from the closest call, which may be about other products** (e.g. a PIN on infusion pumps beside a last call on bedpan washers). The PIN line says what is announced.
- **Supplier keys are still cross-country** (REVIEW shortcoming 10), so a bidder list can show a sister company from another country.
- **The warranty pattern** reads a number within 120 characters after a warranty word in 13 languages. It was spot-checked, not validated.
- **OpenTender's CC BY-NC-SA licence** reaches the graph through BOUGHT_FROM and the step 3/4 inputs.
- No contact details are kept or shown. E-mails and phone numbers are removed from quoted selection and option text.
