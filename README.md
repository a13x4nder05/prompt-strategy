# prompt-strategy

> **Submission (PromptHack 05, Viran): start at [final/README.md](final/README.md)** — the finished medtech tender-foresight pipeline, its value verdict, dated proof cases and a smoke test.

Build a daily buyer panel from the Viran notice data. Install DuckDB
(`python -m pip install duckdb`) and make sure the notice file
contains the Parquet data. If the checkout contains a Git LFS pointer,
run `git lfs pull --include="*/notices.parquet"` or pass a downloaded
file with `--input /path/to/notices.parquet`.

```bash
python scripts/build_cpv_dataset.py --cpv 45000000 --k 90 --j 30 \
  --output data/generated/construction-45000000-k90-j30.parquet
```

For an anchor date `d`, `prior_calls` counts calls published on days
`d-k` through `d-1`, and `future_calls` counts those on days `d+1`
through `d+j`. The script uses UTC calendar dates and counts distinct
`competition` notice references with the exact notice-level CPV code.
Multiple notices for the same procedure can count separately. A window
of zero days produces zero.

The output includes every buyer with a matching call in the input,
including zero-count days. The buyer key uses country and buyer ID,
falling back to country and normalized buyer name if the ID is missing.
Use `--start` and `--end` to narrow the anchor dates, or a `.csv` output
path to get CSV. Both windows must fit inside the input's overall
competition date range.

The input is a sample with uneven coverage across dates and sources.
A zero means no matching call was recorded in the sample. For a
chronological backtest, use a buyer roster known at the cutoff and
verify coverage for the chosen buyer, category, and time period.

Use the window script to choose separate rules for the past `k` days and
future `j` days:

```bash
python scripts/build_cpv_window_dataset.py --cpv 45000000 --k 90 --j 30 \
  --past-rule call-days --future-rule any-call \
  --output data/generated/construction-45000000-window-k90-j30.parquet
```

The output columns `past_value` and `future_value` contain the two rule
results. Both windows exclude the anchor date. Either rule can be:

- `calls`: total matching calls in the window (past default).
- `call-days`: number of days with at least one matching call.
- `any-call`: 1 if any matching call appears, 0 otherwise (future default).
- A numeric DuckDB aggregate over the daily `call_count` column, such
  as `'avg(call_count)'` or `'max(call_count)'`. Days without calls
  contribute a daily count of zero.
- A numeric DuckDB expression prefixed with `scalar:`, evaluated once
  per buyer and anchor date. For a random control, use
  `--future-rule 'scalar:1 + floor(random() * 10)::INTEGER'` to draw
  an integer from 1 to 10 without using any future calls. The window
  lengths still determine eligible anchor dates.

To reproduce the former binary script's values, set `--past-rule calls
--future-rule any-call` and use the same number for `--k` and `--j`.

Use repeatable `--feature NAME LAMBDA` arguments to apply each Python
lambda to both windows and add its two output columns:

```bash
python scripts/build_cpv_window_dataset.py \
  --input training-data/raw/notices.parquet --cpv 45000000 --k 90 --j 30 \
  --feature calls 'lambda days: sum(days)' \
  --feature 'active days' 'lambda days: sum(count > 0 for count in days)' \
  --feature 'any call' 'lambda days: any(days)' \
  --output data/generated/construction-window-features.parquet
```

For example, the first feature adds `calls previous 90 days` and
`calls next 30 days`. Each lambda receives a tuple of daily call
counts in chronological order, with zeros for days without calls.
Both windows exclude the anchor date. A zero-day window receives an
empty tuple. A lambda returns a number or a boolean (written as 0 or 1)
or `None` to write a missing value. The regular `past_value` and
`future_value` columns are still available.

For a full-history buyer summary, set `--k` to the number of calendar
days from the first through the last notice, `--j 0`, and set both
`--start` and `--end` to the day after the last notice. The lambda
`lambda days: sum(days) / len(days) if days else None` then gives
average calls per day, including the last notice date and days with
zero calls.

Run Pearson's chi-squared test of independence on the past and future
values with:

```bash
python -m pip install scipy
python scripts/test_cpv_chi_squared.py data/generated/construction-45000000-window-k90-j30.parquet
```

The script accepts Parquet or CSV. Use `--past-column` and
`--future-column` for different column names. It prints the observed and
expected tables, the statistic, the degrees of freedom, and the rejection
decision at each of 0.10, 0.05, and 0.01. Rows with missing values are
omitted and reported. Standard cutoffs assume independent observations,
so overlapping windows for the same buyer can overstate the evidence.

To test whether recent activity improves a logistic forecast, build a
panel with `--history-days` and fit both models on the same split:

```bash
python -m pip install scikit-learn
python scripts/build_cpv_window_dataset.py --cpv 45000000 --k 90 --j 30 \
  --history-days 365 --past-rule calls --future-rule any-call \
  --start 2026-03-01 --end 2026-10-27 \
  --output data/generated/construction-logistic-panel.parquet
python scripts/train_cpv_logistic.py data/generated/construction-logistic-panel.parquet \
  --test-start 2026-08-01 --horizon-days 30 \
  --output data/generated/construction-logistic-models.json
```

Here `history_calls` counts calls 91–365 days before the forecast
date. In this mode, buyers enter the panel after their first matching
call in the input. The baseline uses `history_calls`, and the second
model adds the past 90-day count. The trainer accepts a window panel
without `history_calls` too, using the overall training event rate as
the baseline. Set `--horizon-days` to the panel's `--j` value. Training
labels must finish before the first test date. A positive Brier
improvement means that adding the recent feature lowered test loss.
Dates in this example illustrate the workflow on the Viran sample,
whose coverage varies over time.

To fit an exponential distribution for days until the first matching
call, add `--time-to-call` to the panel command:

```bash
python scripts/build_cpv_window_dataset.py --cpv 45000000 --k 90 --j 30 \
  --history-days 365 --time-to-call --start 2026-03-01 --end 2026-10-27 \
  --output data/generated/construction-time-to-call.parquet
python scripts/train_cpv_exponential.py data/generated/construction-time-to-call.parquet \
  --test-start 2026-08-01 --horizon-days 30 \
  --feature history_calls --feature past_value \
  --output data/generated/construction-exponential.json
```

Each row has `days_observed` equal to the first call's day offset or
the full horizon, and `event_observed` equal to 1 if a call appeared.
The constant daily rate is observed first calls divided by follow-up
days. This treats calendar-day offsets as continuous event times.
Repeat `--feature` to also fit a rate that varies with past information.
Use `--predictions forecasts.csv` to export a probability distribution
for each held-out row. The fitted daily rate gives the probability
`1 - exp(-rate * h)` of a call by day `h`. When features are included,
the JSON stores the log of the daily rate as an intercept plus a
weighted sum of the original feature values.

To train a 12-month distribution for the first call, build the daily
panel from the committed TED buyer history and fit the monthly hazard
model. Run these commands with new output paths to reproduce the run.

```bash
python -m pip install duckdb numpy scipy
python scripts/build_monthly_tender_panel.py --cpv-group 3310 \
  --start 2019-01-01 --end 2025-11-26 --coverage-end 2026-11-26 \
  --output data/generated/medtech-3310-monthly-panel.parquet
python scripts/train_monthly_tender_hazard.py data/generated/medtech-3310-monthly-panel.parquet \
  --validation-start 2023-01-01 --test-start 2025-01-01 \
  --model-output data/generated/medtech-3310-monthly-model.json \
  --predictions data/generated/medtech-3310-monthly-predictions.parquet
```

Each forecast is made at the end of its date, so features can include
notices published that day. The five features are calls in the last 30
days, calls in the preceding 335 days, days since the last call, whether
a prior information notice appeared in the last 90 days, and days until
the nearest upcoming contract expiry known at the forecast date. TED
does not provide a funding approval signal in this source. Expiry uses
dates or duration-derived dates on awards for a single CPV group, and
days until expiry is missing when no such expiry is known. A buyer
enters the roster after its first recorded notice for the group. The
panel covers TED notices, excluding GB due to its different coverage.

The panel stores the first strictly later matching call and the
coverage end date. Month `m` ends at the forecast date plus `m`
calendar months. For training, an incomplete follow-up month
contributes no observation. Validation and test scores use rows with
12 full months of follow-up. Before validation and test, training
anchor dates must have their 12-month horizon end by the first
evaluation forecast. The trainer learns imputation and scaling from
training only and selects the L2 penalty on validation before refitting.

The JSON contains the three models, preprocessing parameters, and
test scores. The predictions Parquet contains one held-out row per
buyer and date with 12 monthly probabilities and a probability of
no call within 12 months. That final probability includes both calls
that happen later and buyers that never call again. The outcome uses
`1` to `12` for the first-call month and `0` for no call within a year.

The value-based builders use nominal amounts in one currency (EUR by
default) and keep the original count outputs separate:

```bash
python scripts/build_cpv_value_dataset.py --cpv 45000000 --k 90 --j 30 \
  --output data/generated/construction-value-example.parquet
python scripts/build_cpv_value_window_dataset.py --cpv 45000000 --k 90 --j 30 \
  --feature 'peak day' 'lambda amounts: max(amounts, default=0)' \
  --output data/generated/construction-value-features-example.parquet
python scripts/build_cpv_value_series.py --grain 4 \
  --output data/generated/monthly-call-values-example.parquet
python scripts/build_ted_award_value_series.py --grain 4 \
  --output data/generated/monthly-award-values-example.parquet
python scripts/build_monthly_tender_value_panel.py --cpv-group 3310 \
  --start 2019-01-01 --end 2025-11-26 --coverage-end 2026-11-26 \
  --output data/generated/medtech-award-value-example.parquet
```

The Viran builders use the first competition notice per recorded
procedure. A notice total is used only if it belongs to a single CPV
group at the requested granularity. Otherwise, only separately
attributable, priced lots can supply the CPV amount. An absent amount,
an ambiguous allocation, or a different currency counts as unvalued.
Reported amounts can include framework ceilings. They describe notice
values, not final spending. CPV rows can share underlying notices.

In the default window outputs, `past_value` and `future_value` are
known subtotals. Each window also has an unvalued call count and a
`*_total_value` that is missing if any call in the window is unvalued.
The lambda interface passes daily known subtotals. For a one-row-per-buyer
summary, use `build_cpv_value_series.py --mode buyer-average --grain 8
--cpv 45000000 --output buyer-value.csv`. Its known-value average uses
the full calendar span of the input.

The committed raw TED call notices have no reported tender amounts.
The TED value outputs therefore use **award notices**, with one usable
reported amount and an unambiguous CPV group. They keep counts of
unvalued awards. The daily MedTech panel adds past award-value
features using the award publication date. The outcome stays the
date of the next call. The existing models and their predictions
remain based on their original training data.

To rebuild the TED CPV analysis without amendments, run:

```bash
python scripts/filter_ted_amendments.py --cache /tmp/ted-amendments \
  --output data/generated/ted-clean
```

The script checks TED's `change-notice-version-identifier` for the two
committed raw extracts. It writes a clean call list, monthly counts at
2-, 4-, and 8-digit CPV granularity, a list of excluded notices, and an
annual before-and-after audit. The separate filtered buyer Parquet
keeps non-call notices for features and can be passed to
`build_monthly_tender_panel.py --input`. Counts represent unique
publication numbers with marked amendments excluded. Remaining
notices can still belong to the same procurement if TED has no
amendment link.

### All TED CPV divisions

Install DuckDB (`python -m pip install duckdb`) and have `curl` available.
Download TED's official monthly XML packages, then filter them locally.
The month range is inclusive. For an individual daily edition, use
`--issue YYYYNNNNN` with the OJ S issue number.

```bash
python scripts/fetch_ted_archives.py --start 2016-11 --end 2026-10 \
  --output data/generated/ted-archives
python scripts/filter_ted_archives.py data/generated/ted-archives/*.tar.gz \
  --output data/generated/ted-all-clean
```

The downloader runs up to three transfers at once and skips completed archives
on reruns. A full history needs disk space for the compressed archives plus
the filter's temporary metadata. Filtering streams XML from the archives in
parallel and makes no API requests.

The filter writes notice metadata for all CPV divisions, a separate audit
of removed eForms changes, legacy corrigenda and published contract
modifications, and an annual before-and-after CSV. The
`ted-new-call-notices.parquet` and `ted-new-calls-by-cpv-month.parquet` outputs
use the same schema as the earlier CPV analysis. They count distinct
publication numbers. An unlinked republication can still be counted separately.

To reproduce the filtered report on monthly estimated call values:

```bash
python scripts/index_viran_ted_amendments.py --output viran-amendments.parquet
python scripts/build_cpv_value_series.py --grain 2 \
  --exclude-amendments viran-amendments.parquet --output viran-cpv2-filtered.parquet
python scripts/build_cpv_value_series.py --grain 4 \
  --exclude-amendments viran-amendments.parquet --output viran-cpv4-filtered.parquet
python scripts/report_cpv_value_variance.py --input viran-cpv4-filtered.parquet \
  --divisions viran-cpv2-filtered.parquet --amendments viran-amendments.parquet \
  --output cpv-normalized-value-variance-filtered.pdf
```

The value filter excludes marked TED amendments and restricts TED
records to contract notice forms before choosing the first notice per
procedure. Other sources keep their first competition per recorded
tender ID. Value charts leave months without priced calls blank. The
rankings compare the variance of monthly known EUR subtotals divided
by the squared mean, using CPV groups with usable prices in every
month of the comparison window.

### Monthly CPV 33 new-call forecast

Install the model dependencies with `python -m pip install duckdb numpy pandas scipy statsmodels`.
Build the full-division amendment index, create the chronological feature sets,
then fit the next-month model from the training Parquet.

```bash
python scripts/index_ted_demand_amendments.py --start 2016-12-01 --end 2026-11-01 \
  --cache /tmp/ted-demand-amendments --output data/generated/ted-cpv33-demand/amendments.jsonl
python scripts/build_ted_demand_features.py --start 2016-12-01 --end 2026-11-01 \
  --test-start 2025-11-01 --amendments data/generated/ted-cpv33-demand/amendments.jsonl \
  --output data/generated/ted-cpv33-demand
python scripts/train_ted_demand_model.py --train data/generated/ted-cpv33-demand/train.parquet \
  --model-output data/generated/ted-cpv33-demand/model.json
```

The target is the count of distinct TED contract notice publications with a
`33*` code. The index queries eForms revisions across that whole division
and the three institutional predictor families. The target and predictors
exclude TED-marked revisions. Standalone legacy corrigenda have a different
notice type and are excluded by the call and prior notice definitions.
Unlinked republications can still count separately.

Each target month uses history through the previous month's end. Features
include call history, seasonal terms, a reporting-regime indicator, prior
notices, and related health-facility construction, maintenance and IT calls.
The model uses forecast-month weekdays as a proxy for TED publication days.
The first 12 months supply history. The input end is exclusive, so pass only
complete months. `monthly-notice-counts.csv` records the raw feature series
and the number of call revisions removed each month.

The fit reads only `train.parquet`, with preprocessing learned from that
file. For new feature rows, use the trainer's `--predict` mode with
`--model-input` and `--predictions-output` to obtain expected counts and an
80 percent prediction interval. Add `--spike-threshold` to get the probability
that the count exceeds a specified threshold.

Run the chronological holdout comparison with:

```bash
python scripts/backtest_ted_demand_model.py \
  --train data/generated/ted-cpv33-demand/train.parquet \
  --test data/generated/ted-cpv33-demand/test.parquet \
  --model data/generated/ted-cpv33-demand/model.json \
  --output data/generated/ted-cpv33-demand
```

This scores the frozen model, last year's count for the same month, and
monthly refits with and without the leading signals. Each refit uses labels
from earlier months only. The spike threshold uses the historical 90th
percentile of current-to-last-year count ratios available at each cutoff.
Outputs include the monthly forecasts and a JSON metrics summary.

### State-space forecast for monthly CPV 33 volume

This model fits a changing local level, a fixed 12-month seasonal pattern,
and the eForms transition indicator to log new calls per TED publication day.
It uses the official issue calendar, including weekday holidays. Fit uses
only the supplied training file.

```bash
python scripts/train_ted_demand_state_space.py fetch-calendar --start-year 2017 --end-year 2026 \
  --output data/generated/ted-cpv33-demand/publication-calendar.csv
python scripts/train_ted_demand_state_space.py fit \
  --train data/generated/ted-cpv33-demand/train.parquet \
  --calendar data/generated/ted-cpv33-demand/publication-calendar.csv \
  --model-output data/generated/ted-cpv33-demand/state-space-model.json
```

The `forecast` command takes `--model` and `--calendar`. It outputs the
expected new call count, the median and the 80 percent prediction interval
for the month immediately after training. Extend the official calendar
when that month falls outside the saved dates.

To backtest the state-space model alongside the earlier benchmarks:

```bash
python scripts/backtest_ted_demand_model.py \
  --train data/generated/ted-cpv33-demand/train.parquet \
  --test data/generated/ted-cpv33-demand/test.parquet \
  --model data/generated/ted-cpv33-demand/model.json \
  --state-space-model data/generated/ted-cpv33-demand/state-space-model.json \
  --calendar data/generated/ted-cpv33-demand/publication-calendar.csv \
  --output data/generated/ted-cpv33-demand/state-space-backtest
```

Both state-space variants update the underlying level from counts observed
by each forecast date. One keeps the original parameter estimates, and
the other also refits those estimates each month. The calendar-adjusted
baseline multiplies last year's count per publication day by this month's
publication days.

### Monte Carlo forecast check

Generate synthetic CPV 33 count histories and backtest the state-space model:

```bash
python scripts/simulate_ted_demand.py \
  --train data/generated/ted-cpv33-demand/train.parquet \
  --calendar data/generated/ted-cpv33-demand/publication-calendar.csv \
  --output data/generated/ted-cpv33-demand/monte-carlo
python sites/cpv33-forecast/build.py
```

The simulator fits seasonality, a trend and the eForms shift to historical
log calls per publication day. It resamples residuals in six-month blocks
from the training period and restores the TED publication calendar. Each
synthetic path gets its own fit on its first 95 months, then the model
updates its state but keeps parameters fixed through the 12 test months.
The simulator reads the real training data only.

The output directory contains the full simulated datasets, individual
test forecasts, and aggregate scores. The site embeds the first six paths
with the same hover, forecast slider, horizons, and intervals as the
historical chart.

### Buyer-level monthly forecast using the provided Viran data

This pipeline uses the Viran/Hugging Face `notices.parquet` and `documents.parquet`.
It forecasts the expected count of new competition procedures for one public buyer in
one calendar month. The default category is `33`. Set `--cpv` to another prefix or
`all`. A procedure counts once per buyer, on its first recorded competition notice.
The target matches CPVs on that notice and its lots.

```bash
python -m pip install -r scripts/viran-buyer-month-requirements.txt
# Set OPENAI_API_KEY in your shell for uncached embedding requests.
python scripts/viran_buyer_month_forecast.py train \
  --documents /path/to/downloaded/documents.parquet
python scripts/viran_buyer_month_forecast.py predict \
  --model data/generated/viran-buyer-month/cpv-33-embeddings.joblib \
  --buyer-id 232100-0016 --country SE --month 2026-11 \
  --documents /path/to/downloaded/documents.parquet
```

Pass `--notices` to use a different copy or an updated history snapshot. The default
is the downloaded Viran file or the copy in `training-data/raw`. The documents file
must be an actual Parquet download. To train with counts and metadata alone, run
`train --tabular-only`. That produces `cpv-33-tabular.joblib` and takes no API key.
`predict` defaults to the next calendar month and reads the buyer's notices from
the prior three calendar months. Buyer IDs are scoped by country. Missing IDs and
known placeholders such as `ORG-0001` are excluded.

The text model uses OpenAI `text-embedding-3-small` for each notice's title,
description and lot text, plus the extracted text of each directly attached file.
Long files are chunked and pooled, and completed embedding requests are cached
locally in SQLite. Document embeddings are averaged per notice. Separate PCAs
for notice and file text are fitted on the training histories, then reduced
vectors are pooled by lookback month and for prior-information notices. XGBoost
uses those text features with recent notice counts, recency, reported EUR values,
and calendar-month features.

By default the report compares models on September and October 2026, with March
through August used for training. The saved model is then refit through October.
The input is a sample with varying source coverage, so the target is the number
of calls recorded by the dataset. Document rows provide no release timestamp.
The attached notice date serves as a proxy, and joins require both the exact
notice reference and the procedure ID.

Run the expanding-window backtest with:

```bash
python scripts/backtest_viran_buyer_month.py
```

The default run tests June through October 2026, starting with March through May
as training data and refitting before each forecast month. It writes pooled and
monthly results under `data/generated/viran-buyer-month/backtest`. The event Brier
score measures the probability of at least one new matching call. The count
Brier score covers the entire Poisson predictive distribution. Both use the
model's predicted count as the Poisson mean, and lower scores are better.
Add `--with-embeddings --documents /path/to/downloaded/documents.parquet` to also
evaluate the embedding model.

### Monthly forecast for all CPV codes

Use this entry point for a separate expected count and probability of at least
one call for each CPV code. It uses the full dated Viran history and trains a
single pooled XGBoost model for buyer × CPV × month. The final snapshot month
can supply forecast history and is excluded from outcome training and scoring
because it is incomplete. CPVs on the notice and its lots are deduplicated.
A multi-CPV procedure counts once for each of its listed codes. Codes carrying a
check digit are normalized to eight digits. Division-only tags stay at two digits.

```bash
python scripts/viran_all_cpv_forecast.py train
python scripts/viran_all_cpv_forecast.py predict --buyer-id 232100-0016 --country SE \
  --output buyer-forecast.csv
```

Pass `--notices` at prediction time to supply a buyer's recent history in the
Viran Parquet schema. The saved model supplies the known code catalogue and the
market activity observed through training. Buyer features use the three preceding
calendar months. Forecasts are for one calendar month.

For the text model, use `train --with-embeddings --documents /path/to/documents.parquet`
and set `OPENAI_API_KEY` for uncached requests. Select the resulting
`all-cpv/embeddings/model.joblib` with `predict --model` and pass the matching
documents file. The inputs include historical notice and lot text and directly
linked attachment text. Separate PCAs are fitted within each training fold.
The features pool those projections by buyer, month, exact CPV, and advance-notice
history. Attachment release dates are inferred from the linked notices.

The script writes pooled, monthly, and per-CPV Brier results. Each fold scores
every buyer against all codes available before the test month. Positive outcomes
for codes first seen during the test month count as missed forecasts.

### CPV market forecast with a buyer distribution

This forecast takes a 2–8 digit CPV prefix. It counts distinct procedures whose
first competition notice or its lots match that prefix. It forecasts the total
for the next calendar month and allocates the expected count across public
buyers. The total includes procedures with missing or ambiguous buyer IDs.

```bash
python scripts/viran_cpv_market_forecast.py train
python scripts/viran_cpv_market_forecast.py predict --cpv 45
```

Supply `--month YYYY-MM` to choose a forecast month after the model cutoff.
The JSON gives the total and top buyers. The CSV gives the full buyer
distribution, including a bucket for new or unidentified buyers. A buyer's
share is its expected fraction of all calls. Its probability of issuing at
least one call is computed from its expected count under Poisson allocation.
Buyer shares sum to one and expected buyer counts sum to the market total.

The aggregate XGBoost model uses historical category volume, advance notices,
overall activity, and seasonality. Buyer allocation is fitted from historical
buyer activity by category and division, advance notices, and market activity.
For text features in the aggregate model, use `train --with-embeddings
--documents /path/to/documents.parquet` with `OPENAI_API_KEY` set. Then select
the resulting embeddings model and documents file at prediction time.
The buyer allocation uses the same metadata features in both variants.

Run `python scripts/backtest_viran_cpv_market.py` after fitting the market
model to refit and test it month by month against a three-month average. The
script writes count scores, buyer-allocation scores, and the division series
used by the website under `data/generated/viran-buyer-month/cpv-market/rolling`.
The final incomplete month is visible on the chart and excluded from scoring.
