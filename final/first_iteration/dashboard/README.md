# Tender Foresight 2027: the dashboard

A React app (Vite, TypeScript, light theme in viran.ai's design system: Public Sans, navy, teal and amber) for browsing the pipeline's 2027 output: 9,423 predicted medtech calls, the knowledge graph behind them (step 5), the drafted call briefs (step 6) and the feed per company. It replaces the four self-contained HTML pages the pipeline used to write.

## Run it

From `final/first_iteration/`, write the data (a few seconds; it reads `results/step5/`, `results/step6/` and `results/deals/`):

```bash
python run.py dashboard_data
```

Then, from `final/first_iteration/dashboard/`:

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
- **Detail panel.** Three tabs:
  - **Why:** each signal with links to the TED notices behind it.
  - **Call brief:** the drafted call, each line with its source level and notice numbers.
  - **Competition:** the incumbent, the likely winners, the best-fitting suppliers and the buyer's past suppliers.

  The header's graph button (or `g`) opens the call in the graph.

**Map**

Every call matching the filters, on OpenStreetMap. The world is shown once: it doesn't repeat sideways, and panning stops at its edges.
- **One pin per buyer.** The number is its calls, and the ring shows their deal types. Nearby buyers merge into rings; click to zoom in.
- **Zoomed in:** clustering stops at zoom 13, buyer names show from zoom 11, and buyers sharing a point are laid out on a small spiral rather than stacked.
- **Popups** list the buyer's calls; click one for its details.
- **Placement:** each buyer sits at its postal address from its latest TED notices (eForms buyer street, postcode and city, `python run.py pull_buyer_addresses`), geocoded with OpenStreetMap Nominatim (`python run.py geocode_buyers`, about an hour, cached in `data_raw/geocode/`). Where the street can't be found it falls back to the postcode, then the city, then the buyer's NUTS 3 region centre (Eurostat GISCO, `python run.py pull_nuts_points`). The popup says which.
- **Coverage (29 Nov 2026):**
  - 1,379 of 2,786 buyers at their street address, 1,094 at their postcode and 42 at their city (feed of 29 Nov 2026, 14:46).
  - The other 271 sit at their NUTS 3, NUTS 2 or country centre: mostly buyers new to the third-iteration feed, whose addresses aren't pulled yet (rerun `pull_buyer_addresses` and `geocode_buyers`), and pre-medtech buyers with no TED address.
- The map shows one copy of the world. It opens on mainland Europe; overseas territories (Réunion, Guadeloupe, …) are a zoom-out away.

**Graph**

Opens on an **overview of all countries, buyers/institutions and deals**:
- Click countries (several allowed) to list their buyers, most promising first.
- Click buyers to list their predicted calls.
- Each card's bar shows its deal-type mix, and the chips at the top switch deal types (shared with the other views' filters).
- Click a deal, or a buyer's graph icon, to open its own graph.

The focused graphs are laid out in columns from evidence to suppliers:

| Focus | Columns |
|---|---|
| A call | Evidence (notices, linked to TED) → Signals → the predicted call → Buyer & context → Suppliers (incumbent, likely winners, best fits, past suppliers) |
| A buyer | Past suppliers → the buyer → its predicted calls → their incumbents |
| A company | The company → renewals to defend → calls to win → competitors |

- Solid links are facts from published notices; dashed links are model predictions.
- Hover a card to trace its links; cards with a chevron expand to their rows.
- Click a buyer, call or company name to put it at the centre; *Back* and *All countries* return.

**Company view**

Pick a supplier to see its feed as it would:

- **Defend:** its own renewals, most at risk first.
- **Attack:** its best opportunities, filtered by deal type.
- The competitors it meets most often, and where its feed is.
- Exports its feed as CSV.

**Method & accuracy**

- The deal-type definitions and thresholds.
- The new-category and new-buyer model scores.
- The call-brief backtest against the country × group baseline, by subset.
- Caveats.

**Keyboard shortcuts**

| Key | Action |
|---|---|
| `/` | Search |
| `1`–`5` | Switch view |
| `j` / `k` | Next or previous call |
| `s` | Shortlist the open call |
| `g` | Open the call in the graph |
| `Esc` | Close the panel |
| `?` | List the shortcuts |


## Data files

`pipeline/dashboard.py` writes `public/data/`:

| File | What |
|---|---|
| `meta.json` | Counts, deal-type counts, CPV groups, signal kinds, the brief backtest, model scores |
| `tenders.json` | One record per predicted call (columnar): deal type, window, chances, incumbent, signals, likely winners and bidders, buying cycle, brief value and confidence, map position |
| `feed.json` | The feed per company: companies, then (company, call, own renewal, relevance, expected value) rows |
| `graph/b<i>.json` | The graph around buyer *i*: its calls, signals, evidence notices, incumbents, likely winners, fitting suppliers (top 10), past suppliers (top 25), context, and the call briefs. Loaded when needed (largest 0.2 MB) |

## Data problems found while building it

Building the dashboard turned up three quirks in the step-5 outputs, now fixed in `pipeline/graph.py` (see the caveats in [STEPS_5_6.md](../STEPS_5_6.md)):

- **Repeated feed rows.** The company feed listed "1 open renewal + 3 new buyer" tenders once per deal type: 3,243 repeated rows. They caused duplicate list keys in the company view and inflated per-company sums. Now one row per company, tender and role.
- **Signal texts that contained the separator.** `signals` was joined with "; ", which 1,090 texts contain, so the detail panel showed fragments as separate signals. Now joined with " | ", one text per signal kind.
- **Expected value for own renewals.** `expected_value` fell back to the call chance for a company's own renewals, which overstated "expected wins" (220 for one supplier). It is now empty for own renewals.
