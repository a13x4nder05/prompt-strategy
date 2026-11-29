"""Forecast the next medtech competition from dated TED award expiries."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import string_hash, write_json

ROOT = Path(__file__).resolve().parents[2]
MONTH_DAYS = 30
HORIZONS = 6
DAYS = MONTH_DAYS * HORIZONS
GROUPS = ("3300", *(f"331{i}" for i in range(10)))
BASE_COLUMNS = (
    "pair_calls_90d", "pair_calls_365d", "pair_calls_3y", "days_since_pair_call",
    "pair_awards_365d", "pair_awards_3y", "days_since_pair_award", "buyer_calls_365d",
    *(f"group_{g}" for g in GROUPS), "season_sin", "season_cos",
    *(f"horizon_{m}" for m in range(1, HORIZONS+1)),
)
EXPIRY_COLUMNS = ("ends_overdue_90d", "ends_in_next_30d", "ends_in_days_31_90",
                  "ends_in_days_91_180", "ends_in_days_181_365",
                  "days_since_nearest_end", "days_to_nearest_end")


def load(db, source, raw):
    db.read_parquet(str(source)).create_view("history")
    data = db.execute("""
        SELECT buyer, min(buyer_name), group_code, kind, pub::DATE, min(pubno)
        FROM history, unnest(groups) AS c(group_code)
        WHERE kind IN ('call', 'award') AND buyer IS NOT NULL AND buyer <> ''
            AND country IS NOT NULL AND country <> 'GB'
            AND (group_code = '3300' OR starts_with(group_code, '331'))
        GROUP BY buyer, group_code, kind, pub::DATE
        ORDER BY pub::DATE
    """).fetchall()
    expiry_rows = db.execute("""
        WITH raw_awards AS (
          SELECT "publication-number" AS ref, "contract-duration-end-date-lot" AS end_dates
          FROM read_json(?, format='newline_delimited',
               columns={'publication-number': 'VARCHAR', 'contract-duration-end-date-lot': 'VARCHAR[]'})
          WHERE len("contract-duration-end-date-lot") > 0
        )
        SELECT h.buyer, h.groups[1] AS cpv, h.pub::DATE AS published, h.pubno,
               list(DISTINCT try_cast(left(end_date, 10) AS DATE))
        FROM history h
        JOIN raw_awards a ON a.ref = h.pubno
        CROSS JOIN unnest(a.end_dates) AS e(end_date)
        WHERE h.kind='award' AND len(h.groups)=1 AND len(h.winners)>0
          AND h.country IS NOT NULL AND h.country <> 'GB' AND h.buyer IS NOT NULL AND h.buyer <> ''
          AND try_cast(left(end_date, 10) AS DATE) >= h.pub::DATE
        GROUP BY h.buyer, cpv, published, h.pubno
        ORDER BY published, h.pubno
    """, [str(raw)]).fetchall()
    calls, awards, buyer_calls, ends, names = (defaultdict(list) for _ in range(5))
    for buyer, name, code, kind, day, ref in data:
        names[buyer] = name
        if kind == "call":
            calls[buyer, code].append((day.toordinal(), ref or ""))
            buyer_calls[buyer].append(day.toordinal())
        else:
            awards[buyer, code].append(day.toordinal())
    for buyer, code, published, ref, values in expiry_rows:
        if code in GROUPS:
            for end in sorted(values):
                ends[buyer, code].append((published.toordinal(), end.toordinal(), ref))
    first, last = db.execute("SELECT min(pub::DATE), max(pub::DATE) FROM history").fetchone()
    return calls, awards, buyer_calls, ends, names, first, last


def preceding(values, t, windows):
    i = bisect_left(values, t)
    return (*(i - bisect_left(values, t - w, 0, i) for w in windows),
            min(1096, t - values[i-1]) if i else 1096)


def month_features(t, base, expiries):
    rows = []
    for index in range(HORIZONS):
        day = t + index * MONTH_DAYS
        month = date.fromordinal(day).month
        angle = 2 * np.pi * (month - 1) / 12
        standard = (*base, np.sin(angle), np.cos(angle),
                    *(int(i == index) for i in range(HORIZONS)))
        a, b, c, d, e, f = (bisect_left(expiries, day + n) for n in (-90, 0, 30, 90, 180, 365))
        past = min(366, day-expiries[b-1]) if b else 366
        future = min(366, expiries[b]-day) if b < len(expiries) else 366
        rows.append((*standard, b-a, c-b, d-c, e-d, f-e, past, future))
    return rows


def examples(inputs, origins, with_outcomes):
    calls, awards, buyer_calls, ends, names = inputs
    records, features = [], []
    for (buyer, code), contracts in ends.items():
        # End dates obtained from multiple published awards are counted once per date.
        known_end = {}
        pos = 0
        pair_calls = calls[buyer, code]
        call_days = [d for d, _ in pair_calls]
        for origin in origins:
            t = origin.toordinal()
            while pos < len(contracts) and contracts[pos][0] < t:
                published, expiry, ref = contracts[pos]
                known_end[expiry] = (published, ref)
                pos += 1
            exp = sorted(d for d in known_end if t-90 <= d < t+365)
            if not exp:
                continue
            prior = preceding(call_days, t, (90, 365, 1095))
            prior_awards = preceding(awards[buyer, code], t, (365, 1095))
            total = preceding(buyer_calls[buyer], t, (365,))[0]
            base = (*prior, *prior_awards, total, *(int(g == code) for g in GROUPS))
            if with_outcomes:
                idx = bisect_left(call_days, t)
                next_day, ref = pair_calls[idx] if idx < len(pair_calls) else (t+DAYS, "")
                label = 1 + (next_day-t)//MONTH_DAYS if next_day < t+DAYS else 0
            else:
                next_day, ref, label = t+DAYS, "", None
            closest = min(exp, key=lambda d: abs(d-t))
            records.append({"buyer": buyer, "buyer_name": names[buyer], "cpv_group": code,
                            "forecast_start": origin, "nearest_known_end": date.fromordinal(closest),
                            "expiry_award_ref": known_end[closest][1],
                            "expiry_award_published": date.fromordinal(known_end[closest][0]),
                            "observed_bin": label,
                            "next_call_date": date.fromordinal(next_day) if label else None,
                            "next_call_ref": ref if label else None})
            features.append(month_features(t, base, exp))
    return pd.DataFrame(records), np.asarray(features, dtype=np.float32)


def train_models(features, labels):
    month = np.arange(1, HORIZONS+1)[None, :]
    active = (labels[:, None] == 0) | (month <= labels[:, None])
    targets = (labels[:, None] == month)[active]
    if len(np.unique(targets)) != 2:
        raise ValueError("The training set must contain both first calls and observed at-risk months.")
    models = {}
    for name, width in (("buyer_history", len(BASE_COLUMNS)),
                        ("history_plus_expiry", features.shape[-1])):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=500))
        model.fit(features[active, :width], targets)
        models[name] = model
    return models


def distribution(model, features, width):
    hazards = model.predict_proba(features[..., :width].reshape(-1, width))[:, 1]
    hazards = hazards.reshape(-1, HORIZONS)
    survive = np.cumprod(1-hazards, axis=1)
    previous = np.column_stack([np.ones(len(hazards)), survive[:, :-1]])
    return np.column_stack([survive[:, -1], hazards * previous])


def score(y, p):
    truth = np.eye(HORIZONS+1)[y]
    result = {
        "distribution_log_loss": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "distribution_brier": float(np.square(p-truth).sum(axis=1).mean()),
        "ranked_probability_score": float(np.square(
            p[:, 1:].cumsum(axis=1)-truth[:, 1:].cumsum(axis=1)).mean()),
        "horizons": {},
    }
    for month in (1, 3, 6):
        yes = (y > 0) & (y <= month)
        probability = p[:, 1:month+1].sum(axis=1)
        result["horizons"][month * MONTH_DAYS] = {
            "positives": int(yes.sum()), "brier": float(np.square(probability-yes).mean()),
            "roc_auc": float(roc_auc_score(yes, probability)) if yes.any() and not yes.all() else None,
            "average_precision": float(average_precision_score(yes, probability)) if yes.any() else None,
        }
    return result


def export(frame, predictions, destination):
    out = frame.copy()
    for label, p in predictions.items():
        out[f"{label}_no_call"] = p[:, 0]
        for month in range(1, HORIZONS+1):
            out[f"{label}_days_{(month-1)*MONTH_DAYS+1}_{month*MONTH_DAYS}"] = p[:, month]
    return out, destination


def monthly_starts(start, end):
    return [stamp.date() for stamp in pd.date_range(start, end, freq="MS")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notices", type=Path,
                        default=ROOT / "data/generated/ted-buyer-notices-without-call-amendments.parquet")
    parser.add_argument("--raw-awards", default=str(ROOT / "final/first_iteration/data_raw/ted_buyer/ted_med_202[3-6]*.jsonl"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 1, 1))
    parser.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 1, 1))
    parser.add_argument("--coverage-end", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=ROOT / "second-iteration/outputs/ted-expiry")
    args = parser.parse_args()
    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        *inputs, first, last = load(db, args.notices, args.raw_awards)
        last = args.coverage_end or last
        if not (first + timedelta(days=1095) <= args.start < args.test_start < last):
            parser.error("The start must have three years of buying history and precede the test and coverage end.")
        observed_last = db.execute("SELECT max(pub::DATE) FROM history").fetchall()[0][0]
        if last > observed_last:
            parser.error("Coverage end exceeds the observed archive.")
        train_origins = monthly_starts(args.start, args.test_start - timedelta(days=DAYS))
        test_origins = monthly_starts(args.test_start, last - timedelta(days=DAYS-1))
        train, x = examples(inputs, train_origins, True)
        test, t = examples(inputs, test_origins, True)
        if train.empty or test.empty:
            parser.error("Training and test both require at least one eligible buyer, category and date.")
        y = train.observed_bin.to_numpy(dtype=int)
        z = test.observed_bin.to_numpy(dtype=int)
        models = train_models(x, y)
        widths = {"buyer_history": len(BASE_COLUMNS), "history_plus_expiry": len(BASE_COLUMNS)+len(EXPIRY_COLUMNS)}
        predictions = {key: distribution(model, t, widths[key]) for key, model in models.items()}
        rates = (np.bincount(y, minlength=HORIZONS+1)+.5) / (len(y)+.5*(HORIZONS+1))
        predictions["constant_train_distribution"] = np.broadcast_to(rates, (len(test), HORIZONS+1))
        args.output.mkdir(parents=True, exist_ok=True)
        def write_predictions(rows, probabilities, name):
            frame, path = export(rows, probabilities, args.output / name)
            db.register("forecast_output", frame)
            db.execute("COPY forecast_output TO ? (FORMAT PARQUET)", [str(path)]).fetchall()
            db.unregister("forecast_output")
        write_predictions(test, predictions, "heldout-predictions.parquet")

        # Refit the deployment model only after freezing the held-out scores.
        resolved = monthly_starts(args.start, last - timedelta(days=DAYS-1))
        deployment, d = examples(inputs, resolved, True)
        deployment_models = train_models(d, deployment.observed_bin.to_numpy(dtype=int))
        live, live_features = examples(inputs, [last + timedelta(days=1)], False)
        if not live.empty:
            live_predictions = {key: distribution(model, live_features, widths[key])
                                for key, model in deployment_models.items()}
            write_predictions(live, live_predictions, "latest-forecast.parquet")
    report = {
        "source": str(args.notices), "source_sha256": string_hash(args.notices),
        "raw_expiry_source": args.raw_awards, "coverage_end": last,
        "target": "first new competition in the same buyer and four-digit medtech CPV group",
        "required_expiry": "explicit date published before forecast, single CPV award with named winner",
        "forecast_origins": "start of the day; days 1–180 include forecast date",
        "train_origins": train_origins, "test_origins": test_origins,
        "train_rows": len(train), "test_rows": len(test), "test_buyers": test.buyer.nunique(),
        "test_positive_rows": int((z > 0).sum()), "test_distinct_call_refs": test.next_call_ref.nunique(),
        "metrics": {key: score(z, p) for key, p in predictions.items()},
        "slices": {name: {"rows": int(mask.sum()), "metrics": {
            key: score(z[mask], p[mask]) for key, p in predictions.items()}}
            for name, mask in {"no_pair_call_in_last_365_days": t[:, 0, 1] == 0,
                               "pair_call_in_last_365_days": t[:, 0, 1] > 0}.items() if mask.any()},
        "live_origin": last + timedelta(days=1), "live_rows": len(live),
        "limitations": ["A same-buyer category call can be a different purchase.",
                        "Published dates can change. Missing extension notices are possible.",
                        "Overlapping origins can share a future call.",
                        "The repo's TED medtech archive excludes Great Britain for this experiment."],
    }
    write_json(args.output / "summary.json", report)
    joblib.dump({"evaluation_models": models, "deployment_models": deployment_models,
                 "history_columns": BASE_COLUMNS, "expiry_columns": EXPIRY_COLUMNS,
                 "summary": report}, args.output / "model.joblib", compress=3)
    print((args.output / "summary.json").read_text(), end="")


if __name__ == "__main__":
    main()
