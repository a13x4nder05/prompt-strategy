#!/usr/bin/env python3
"""Run Pearson's chi-squared test of independence on a buyer-day panel."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import chi2


def identifier(column):
    return '"' + column.replace('"', '""') + '"'


def print_table(title, past_labels, future_labels, values, format_cell):
    print(f"\n{title} (rows = past, columns = future)")
    print("past / future", *future_labels, sep="\t")
    for label, row in zip(past_labels, values):
        print(label, *(format_cell(cell) for cell in row), sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Buyer-day dataset (.parquet or .csv).")
    parser.add_argument("--past-column", default="past_value")
    parser.add_argument("--future-column", default="future_value")
    args = parser.parse_args()

    reader = {".parquet": "read_parquet", ".csv": "read_csv_auto"}.get(args.input.suffix.lower())
    if reader is None:
        parser.error("input must end in .parquet or .csv")
    if args.past_column == args.future_column:
        parser.error("the past and future columns must be different")

    try:
        with duckdb.connect() as db:
            grouped = db.execute(f"""
                WITH counts AS (
                    SELECT {identifier(args.past_column)} AS past,
                           {identifier(args.future_column)} AS future,
                           count(*) AS frequency
                    FROM {reader}(?)
                    GROUP BY 1, 2
                ),
                ranked AS (
                    SELECT past, future, frequency,
                           dense_rank() OVER (ORDER BY past) AS past_rank,
                           dense_rank() OVER (ORDER BY future) AS future_rank
                    FROM counts
                    WHERE past IS NOT NULL AND future IS NOT NULL
                )
                SELECT * FROM ranked
                UNION ALL
                SELECT NULL, NULL, coalesce(sum(frequency), 0), NULL, NULL
                FROM counts
                WHERE past IS NULL OR future IS NULL
            """, [str(args.input)]).fetchall()
    except duckdb.Error as exc:
        parser.error(str(exc))

    skipped = next(frequency for _, _, frequency, i, _ in grouped if i is None)
    cells = [cell for cell in grouped if cell[3] is not None]
    if not cells:
        parser.error("no rows have both a past and a future value")

    rows = max(cell[3] for cell in cells)
    columns = max(cell[4] for cell in cells)
    if rows < 2 or columns < 2:
        parser.error("the test requires at least two observed values in each column")

    observed = np.zeros((rows, columns), dtype=np.int64)
    past_labels = [""] * rows
    future_labels = [""] * columns
    for past, future, frequency, i, j in cells:
        observed[i - 1, j - 1] = frequency
        past_labels[i - 1] = str(past)
        future_labels[j - 1] = str(future)

    n = int(observed.sum())
    row_totals = observed.sum(axis=1).astype(float)
    column_totals = observed.sum(axis=0).astype(float)
    expected = np.outer(row_totals, column_totals) / n
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    degrees_of_freedom = (rows - 1) * (columns - 1)

    print(f"N = {n:,}. Rows omitted for missing values: {skipped:,}.")
    print_table("Observed counts", past_labels, future_labels, observed, lambda x: f"{x:,}")
    print_table("Expected counts", past_labels, future_labels, expected, lambda x: f"{x:,.4f}")
    print("\nNull hypothesis: past and future values are independent.")
    print(f"Chi-squared statistic: {statistic:.8g}")
    print(f"Degrees of freedom: ({rows} - 1) × ({columns} - 1) = {degrees_of_freedom}")
    p_value = chi2.sf(statistic, degrees_of_freedom)
    print(f"P-value: {p_value:.8g}" if p_value else "P-value: below numerical precision")
    print("\nAlpha\tCritical cutoff\tExceeds cutoff\tDecision")
    for alpha in (0.10, 0.05, 0.01):
        cutoff = chi2.isf(alpha, degrees_of_freedom)
        exceeds = statistic > cutoff
        decision = "Reject H0" if exceeds else "Fail to reject H0"
        print(f"{alpha:.2f}\t{cutoff:.8g}\t{'Yes' if exceeds else 'No'}\t{decision}")

    small_cells = int(np.count_nonzero(expected < 5))
    if small_cells:
        print(f"\nExpected counts below 5: {small_cells} of {expected.size}. "
              "Small expected counts can weaken the chi-squared approximation.")
    print("\nThe standard test assumes independent observations. Overlapping windows "
          "for the same buyer can violate that assumption, so the nominal rejection "
          "decisions can overstate the evidence.")


if __name__ == "__main__":
    main()
