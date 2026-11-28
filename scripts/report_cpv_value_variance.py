#!/usr/bin/env python3
"""Plot normalized variance of monthly reported tender values after filtering."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from textwrap import shorten

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import pandas as pd

INK = "#15243a"
MUTED = "#52627a"
HIGH = "#b04028"
LOW = "#06726a"
BACKGROUND = "#f6f8fc"


class CpvLabels(HTMLParser):
    """Read the two-column English CPV table published by TED."""

    def __init__(self):
        super().__init__()
        self.names = {}
        self.cells = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
        if tag == "td":
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = None
        if tag == "tr" and len(self.cells) == 2:
            code, label = self.cells
            if len(code) == 8 and code.isdecimal():
                self.names[code] = label


def page(title, subtitle):
    fig = plt.figure(figsize=(11.7, 8.3), facecolor=BACKGROUND)
    fig.text(.07, .939, title, fontsize=25, weight="bold", color=INK)
    fig.text(.07, .899, subtitle, fontsize=10, color=MUTED)
    return fig


def plot_history(ax, series, color, recent=False):
    ax.plot(series.index, series, ".-", color=color, linewidth=1.5, markersize=5)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    if recent:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    else:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(axis="both", labelsize=9, colors=MUTED)
    ax.margins(x=.025)


def rank_families(data, window, minimum_calls):
    recent = data[data.month.isin(window) & (data.valued_calls > 0)]
    stats = recent.groupby("cpv").agg(
        priced_months=("month", "nunique"), priced=("valued_calls", "sum"),
        mean_eur=("known_value", "mean"), variance=("known_value", "var"),
    )
    # Population variance over the months of the fixed comparison window.
    stats["normalized"] = stats.variance * (len(window) - 1) / len(window) / stats.mean_eur**2
    stats["cv"] = 100 * stats.normalized.pow(.5)
    stats = stats[(stats.priced_months == len(window)) & (stats.priced >= minimum_calls)]
    return stats.sort_values(["normalized", "cpv"], ascending=[False, True])


def summary_page(stats, data, window, removed, min_calls, titles, high, low, grouping):
    period = f"{window[0]:%b %Y} through {window[-1]:%b %Y}"
    fig = page("Normalized variance of tender values",
               f"All available sectors  /  {grouping}  /  {period}")
    for x, count, label in [
        (.07, f"{data.cpv.nunique():,}", "CPV groups in the source"),
        (.38, f"{len(stats):,}", "groups eligible for ranking"),
        (.69, f"{removed:,}", "TED amendments identified"),
    ]:
        fig.text(x, .809, count, fontsize=24, weight="bold", color=INK)
        fig.text(x, .778, label, fontsize=10, color=MUTED)
    for x, picked, label, color in [
        (.07, high, "Most variable", HIGH),
        (.54, low, "Least variable", LOW),
    ]:
        fig.text(x, .715, label, fontsize=16, weight="bold", color=color)
        fig.text(x, .673, "CPV group", fontsize=9, color=MUTED)
        fig.text(x+.39, .673, "CV", fontsize=9, ha="right", color=MUTED)
        for row, (cpv, record) in enumerate(picked.iterrows()):
            y = .634 - row * .048
            fig.text(x, y, f"{cpv}  {shorten(titles.get(cpv, ''), 43, placeholder='…')}",
                     fontsize=9, color=INK)
            fig.text(x+.39, y, f"{record.cv:.1f}%", fontsize=9, ha="right", color=INK)
    footer = [
        f"Ranking requires a usable amount in every comparison month and at least {min_calls} priced calls over the window.",
        "CV is the standard deviation divided by the mean. Normalized variance is CV squared before percentage conversion.",
        "Each month sums nominal EUR estimates from calls or lots with values attributable to the CPV group.",
        "Amounts are subtotals of priced calls. Missing and ambiguous values and other currencies are excluded.",
        "Source is Viran. TED-marked amendments and TED notices outside contract notice forms are excluded.",
        "Other sources use the first competition notice per recorded tender ID. Cross-source duplicates may remain.",
        "The separate historical TED count extract omits estimated call values. The charts use the Viran date span.",
    ]
    for line, line_y in zip(footer, (.323, .290, .238, .205, .153, .120, .087)):
        fig.text(.07, line_y, line, fontsize=9, color=MUTED)
    return fig


def comparison_page(index, pair, data, months, window, titles, grouping):
    fig = page(f"{grouping}  /  Comparison {index}",
               "Full available history at left  /  Deviation from the comparison-period mean at right")
    for y, (cpv, record, label, color) in zip((.55, .14), pair):
        family = data[data.cpv == cpv].set_index("month").reindex(months)
        known = family.known_value.where(family.valued_calls > 0)
        current = known.reindex(window)
        peak = current.idxmax()
        fig.text(.07, y+.25, f"{label}  ·  {cpv}  {shorten(titles.get(cpv, ''), 64, placeholder='…')}",
                 fontsize=13, color=color, weight="bold")
        fig.text(.07, y+.22, f"CV {record.cv:.1f}%   |   Normalized variance {record.normalized:.4f}"
                 f"   |   {int(record.priced):,} priced calls in comparison window",
                 fontsize=9, color=MUTED)
        left = fig.add_axes([.09, y, .36, .155])
        right = fig.add_axes([.56, y, .35, .155])
        plot_history(left, known / 1e6, color)
        left.set_xlim(months[0], months[-1] + pd.offsets.MonthBegin())
        left.set_ylim(bottom=0)
        left.set_ylabel("EUR millions", color=MUTED, fontsize=9)
        left.axvspan(window[0], window[-1] + pd.offsets.MonthBegin(), color=color, alpha=.1)
        plot_history(right, 100 * (current / record.mean_eur - 1), color, recent=True)
        right.axhline(0, color=MUTED, linewidth=.8)
        right.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        call_count = int(family.loc[peak, "calls"])
        priced_count = int(family.loc[peak, "valued_calls"])
        fig.text(.07, y-.061, f"Peak in comparison window  ·  {peak:%b %Y}  ·"
                 f"  €{current.loc[peak]/1e6:,.2f}m across {priced_count:,} priced of {call_count:,} calls",
                 fontsize=9, color=MUTED)
    fig.text(.07, .038, "Gaps show months without an attributable EUR amount. The shaded band marks the comparison window.",
             fontsize=9, color=MUTED)
    return fig


def write_section(pdf, data, reader, window, removed, min_calls, grain):
    months = pd.date_range(data.month.min(), data.month.max(), freq="MS")
    stats = rank_families(data, window, min_calls)
    examples = min(5, len(stats) // 2)
    if not examples:
        raise ValueError(f"Too few comparable {grain}-digit CPV groups")
    titles = {code[:grain]: name for code, name in reader.names.items() if code[grain:] == "0" * (8-grain)}
    high = stats.head(examples)
    low = stats.tail(examples).iloc[::-1]
    grouping = "Two-digit CPV divisions" if grain == 2 else "Four-digit CPV families"
    fig = summary_page(stats, data, window, removed, min_calls, titles, high, low, grouping)
    pdf.savefig(fig)
    plt.close(fig)
    for index, (upper, lower) in enumerate(zip(high.iterrows(), low.iterrows()), start=1):
        pair = ((*upper, "High variance", HIGH), (*lower, "Low variance", LOW))
        fig = comparison_page(index, pair, data, months, window, titles, grouping)
        pdf.savefig(fig)
        plt.close(fig)
    print(f"Ranked {len(stats)} {grain}-digit CPV groups over {len(window)} months.")
    print(pd.concat([high, low])[["priced", "normalized", "cv"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Filtered four-digit Viran EUR monthly series.")
    parser.add_argument("--divisions", type=Path, help="Optional filtered two-digit Viran EUR monthly series.")
    parser.add_argument("--amendments", type=Path, required=True, help="Viran TED amendment index.")
    parser.add_argument("--cpv-labels", type=Path, help="Optional TED English CPV table in HTML.")
    parser.add_argument("--start", default="2026-05-01")
    parser.add_argument("--division-start", default="2026-02-01")
    parser.add_argument("--end", default="2026-10-01")
    parser.add_argument("--min-priced-calls", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sections = [(args.input, args.start, 4)]
    if args.divisions:
        sections.insert(0, (args.divisions, args.division_start, 2))
    windows = [pd.date_range(start, args.end, freq="MS") for _, start, _ in sections]
    if min(map(len, windows)) < 2 or args.min_priced_calls < 1 or args.output.exists():
        parser.error("Provide at least two comparison months, a positive call minimum and a new output file.")
    with duckdb.connect() as db:
        datasets = [db.read_parquet(str(path)).df() for path, _, _ in sections]
        removed = db.execute("SELECT count(*) FROM read_parquet(?)", [str(args.amendments)]).fetchone()[0]
    for data, (_, _, grain) in zip(datasets, sections):
        if set(data.currency) != {"EUR"} or not data.cpv.str.fullmatch(r"[0-9]{%d}" % grain).all():
            parser.error(f"Expected a monthly series of {grain}-digit CPVs in EUR")
        data["month"] = pd.to_datetime(data.month)
    reader = CpvLabels()
    if args.cpv_labels:
        reader.feed(args.cpv_labels.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output, metadata={"Title": "Normalized variance of tender values by CPV"}) as pdf:
        for data, window, (_, _, grain) in zip(datasets, windows, sections):
            write_section(pdf, data, reader, window, removed, args.min_priced_calls, grain)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
