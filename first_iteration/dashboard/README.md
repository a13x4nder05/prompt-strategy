# Tender Foresight 2027: the dashboard

A React app (Vite, TypeScript) for browsing the pipeline's 2027 output: 9,838 predicted medtech calls, the knowledge graph behind them (step 5), the drafted call briefs (step 6) and the feed per company. It replaces the four self-contained HTML pages the pipeline used to write.

## Run it

From `first_iteration/`, write the data (a few seconds; it reads `results/step5/`, `results/step6/` and `results/deals/`):

```bash
python run.py dashboard_data
```

Then, from `first_iteration/dashboard/`:

```bash
npm install
```

```bash
npm run dev
```

Open http://127.0.0.1:5178. `npm run build` writes a static copy to `dist/` that any web server can host (it needs `dist/data/`, which the build copies from `public/data/`).

The data and `node_modules/` are not committed. `python run.py --scheme 70_15_15 dashboard_data` builds it from the 70/15/15 results instead.

## What is in it

**Opportunities** (the main view)

- **Four deal-type cards.** Click one to filter; shift-click to combine.
  - **Open renewal:** a buyer that calls often in the group and whose incumbent is unlikely to renew.
  - **New category:** a known medtech buyer calling in a group it never bought.
  - **New buyer:** a buyer new to medtech, or pre-medtech with building, maintenance or IT signals.
  - **Watch list:** everything else.
- **Opportunity map.** Each call plotted by its chance of a call against how open the field is. Drag to select an area, click a dot to open it, or use *Sweet spot*.
- **When calls are expected.** Click a month to filter; shift-click to select a range.
- **Top countries.** Click a bar to filter.
- **Filters.** Call chance, incumbent strength, how often the buyer calls (buying cycle), country, CPV group, required signals, brief confidence, value, early warnings, PIN-announced, and your shortlist. Each option shows how many calls it would add.
- **Table.** Sortable and virtualized. Star a row to shortlist it (saved in the browser). *Ranking weights* sets your own priority score from call chance, openness, value and evidence. *Export CSV* downloads the current view, and *Copy link* copies it: every filter and the open call are in the URL.
- **Detail panel.** Four tabs:
  - **Why:** each signal with links to the TED notices behind it.
  - **Call brief:** the drafted call, each line with its source level and notice numbers.
  - **Competition:** the incumbent, the likely winners, the best-fitting suppliers and the buyer's past suppliers.
  - **Graph:** a mini knowledge graph of the call.

**Graph**

The knowledge graph around a call, buyer or company. Buyers and companies are reached from the search bar.

- Double-click a tender, buyer or company to grow the graph from it.
- Drag nodes, zoom and pan.
- Hide node types from the legend.
- Dashed links are predictions (likely wins, fits); solid ones are facts (incumbent, bought from, evidence).
- The side panel lists the selected node's links, and the whole graph as text.

**Company view**

Pick a supplier to see its feed as it would:

- **Defend:** its own renewals, most at risk first.
- **Attack:** its best opportunities, filtered by deal type.
- The competitors it meets most often, and where its feed is.
- Exports its feed as CSV.

**How good is it**

- The deal-type definitions and thresholds.
- The new-category and new-buyer model scores.
- The call-brief backtest against the country × group baseline, by subset.
- Caveats.

**Keyboard shortcuts**

| Key | Action |
|---|---|
| `/` | Search |
| `1`–`4` | Switch view |
| `j` / `k` | Next or previous call |
| `s` | Shortlist the open call |
| `g` | Open the call in the graph |
| `Esc` | Close the panel |
| `?` | List the shortcuts |

There is a light and a dark theme.

## Data files

`pipeline/dashboard.py` writes `public/data/`:

| File | What |
|---|---|
| `meta.json` | Counts, deal-type counts, CPV groups, signal kinds, the brief backtest, model scores |
| `tenders.json` | One record per predicted call (columnar): deal type, window, chances, incumbent, signals, likely winners and bidders, buying cycle, brief value and confidence |
| `feed.json` | The feed per company: companies, then (company, call, own renewal, relevance, expected value) rows |
| `graph/b<i>.json` | The graph around buyer *i*: its calls, signals, evidence notices, incumbents, likely winners, fitting suppliers (top 10), past suppliers (top 25), context, and the call briefs. Loaded when needed (largest 0.2 MB) |

## Data problems found while building it

Both are in the step-5 outputs and are worked around in `pipeline/dashboard.py`; see the caveats in [STEPS_5_6.md](../STEPS_5_6.md).

- **Repeated feed rows.** `step5_company_feed_2027.csv` lists tenders of type "1 open renewal + 3 new buyer" once per deal type: 3,243 repeated company × tender rows. They gave duplicate list keys in the company view and inflated per-company sums. The export keeps one row per company, tender and role.
- **Signal texts that contain the separator.** `step5_tenders_2027.csv` joins signal texts with "; ", which 1,090 texts contain (central purchasing body lists, new-category reasons). The detail panel showed fragments as separate signals with the wrong icon. The export takes each signal's text from the graph's Signal node instead.
- **Own renewals carry an expected value.** In the feed, `expected_value` is `p_call × relevance` for opportunities but falls back to `p_call` for the company's own renewals. Summing it over all rows overstated "expected wins" (220 for one supplier). The dashboard sums it over opportunities only.
