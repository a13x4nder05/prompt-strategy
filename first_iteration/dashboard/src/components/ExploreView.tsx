import { useDeferredValue, useMemo, useState, type CSSProperties } from "react";
import type { Lens, Tender } from "../data";
import { LENSES } from "../data";
import { LENS_META, makePredicate, priority, type Filters } from "../model";
import { useStore } from "../store";
import FilterRail from "./FilterRail";
import { CountryBars, ScatterMap, Timeline } from "./Charts";
import TenderTable, { type SortKey } from "./TenderTable";
import TenderDetail from "./TenderDetail";
import { LensIcon } from "./ui";

export interface Facets {
  lens: Map<string, number>;
  country: Map<string, number>;
  group: Map<string, number>;
  signal: Map<string, number>;
  conf: Map<string, number>;
}

function countBy(ts: Tender[], key: (t: Tender) => string | string[]) {
  const m = new Map<string, number>();
  for (const t of ts) {
    const k = key(t);
    for (const x of Array.isArray(k) ? k : [k]) m.set(x, (m.get(x) ?? 0) + 1);
  }
  return m;
}

/** The filtered calls and the facet counts, shared by the Opportunities and Map views. */
export function useFiltered() {
  const { ds, filters, shortlist, weights } = useStore();
  const f = useDeferredValue(filters);
  const pr = useMemo(() => {
    const a = new Float64Array(ds.tenders.length);
    for (const t of ds.tenders) a[t.i] = priority(t, weights);
    return a;
  }, [ds, weights]);
  const rows = useMemo(() => ds.tenders.filter(makePredicate(f, shortlist)), [ds, f, shortlist]);
  const facets = useMemo<Facets>(() => {
    const by = (skip: keyof Filters) => ds.tenders.filter(makePredicate(f, shortlist, skip));
    return {
      lens: countBy(by("lenses"), (t) => t.lens),
      country: countBy(by("countries"), (t) => t.c),
      group: countBy(by("groups"), (t) => t.g),
      signal: countBy(by("signals"), (t) => t.sk),
      conf: countBy(by("conf"), (t) => t.conf ?? "none"),
    };
  }, [ds, f, shortlist]);
  const noLens = useMemo(() => ds.tenders.filter(makePredicate(f, shortlist, "lenses")), [ds, f, shortlist]);
  return { f, pr, rows, facets, noLens, stale: f !== filters };
}

export default function ExploreView() {
  const { ds, shortlist, selected } = useStore();
  const { f, pr, rows, facets, noLens, stale } = useFiltered();
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "priority", dir: -1 });
  const noBrush = useMemo(() => ds.tenders.filter(makePredicate(f, shortlist, "brush")), [ds, f, shortlist]);
  const noMonths = useMemo(() => ds.tenders.filter(makePredicate(f, shortlist, "months")), [ds, f, shortlist]);
  const noCountry = useMemo(() => ds.tenders.filter(makePredicate(f, shortlist, "countries")), [ds, f, shortlist]);

  const sorted = useMemo(() => {
    const key = sort.key;
    const val = (t: Tender): number | string => {
      switch (key) {
        case "priority":
          return pr[t.i];
        case "p12":
          return t.p12 ?? -1;
        case "keep":
          return t.keep ?? -1;
        case "v":
          return t.v ?? -1;
        case "window":
          return t.w0 ?? "9999";
        case "bn":
          return t.bn.toLowerCase();
        case "c":
          return t.c;
        case "conf":
          return t.conf === "high" ? 3 : t.conf === "medium" ? 2 : t.conf === "low" ? 1 : 0;
        case "inc":
          return (t.inc ?? "~").toLowerCase();
      }
    };
    return [...rows].sort((a, b) => {
      const x = val(a);
      const y = val(b);
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir || pr[b.i] - pr[a.i];
    });
  }, [rows, sort, pr]);

  return (
    <div className={`explore${selected != null ? " has-detail" : ""}`}>
      <FilterRail facets={facets} total={rows.length} />
      <div className="content" style={{ opacity: stale ? 0.85 : 1, transition: "opacity 120ms" }}>
        <LensCards counts={facets.lens} rows={noLens} />
        <div className="charts">
          <ScatterMap all={noBrush} />
          <Timeline all={noMonths} />
          <CountryBars all={noCountry} />
        </div>
        <TenderTable rows={sorted} sort={sort} setSort={setSort} pr={pr} />
      </div>
      {selected != null && ds.tenders[selected] && <TenderDetail t={ds.tenders[selected]} key={selected} />}
    </div>
  );
}

export function LensCards({ counts, rows }: { counts: Map<string, number>; rows: Tender[] }) {
  const { filters, patch } = useStore();
  const med = useMemo(() => {
    const out: Record<string, number> = {};
    for (const l of LENSES) {
      const ps = rows.filter((t) => t.lens.includes(l)).map((t) => t.p12 ?? 0).sort((a, b) => a - b);
      out[l] = ps.length ? ps[Math.floor(ps.length / 2)] : NaN;
    }
    return out;
  }, [rows]);
  const toggle = (l: Lens, additive: boolean) => {
    const on = filters.lenses.includes(l);
    if (additive) patch({ lenses: on ? filters.lenses.filter((x) => x !== l) : [...filters.lenses, l] });
    else patch({ lenses: on && filters.lenses.length === 1 ? [] : [l] });
  };
  return (
    <div className="lenses" role="group" aria-label="Deal types (shift-click to combine)">
      {LENSES.map((l) => {
        const m = LENS_META[l];
        const on = filters.lenses.includes(l);
        return (
          <button
            key={l}
            className="lens-card"
            aria-pressed={on}
            style={{ "--lens": m.color } as CSSProperties}
            onClick={(e) => toggle(l, e.shiftKey || e.metaKey)}
            title={`${m.blurb}\nShift-click to combine deal types.`}
          >
            <span className="title">
              <LensIcon lens={l} size={15} />
              {m.label}
            </span>
            <span className="n">
              {(counts.get(l) ?? 0).toLocaleString("en")}
              <small>{isNaN(med[l]) ? "–" : `typical chance ${Math.round(med[l] * 100)}%`}</small>
            </span>
            <span className="short">{m.short}</span>
          </button>
        );
      })}
    </div>
  );
}
