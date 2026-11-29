import { useMemo, useState } from "react";
import { Funnel, ArrowCounterClockwise } from "@phosphor-icons/react";
import { useStore } from "../store";
import { activeFilterCount, EMPTY_FILTERS, eur, monthLabel, SIGNAL_LABEL } from "../model";
import type { Facets } from "./ExploreView";

const COUNTRY: Record<string, string> = {
  AL: "Albania", AT: "Austria", BE: "Belgium", BG: "Bulgaria", CH: "Switzerland", CY: "Cyprus", CZ: "Czechia", DE: "Germany",
  DK: "Denmark", EE: "Estonia", EL: "Greece", ES: "Spain", FI: "Finland", FR: "France", GE: "Georgia", HR: "Croatia",
  HU: "Hungary", IE: "Ireland", IS: "Iceland", IT: "Italy", LI: "Liechtenstein", LT: "Lithuania", LU: "Luxembourg",
  LV: "Latvia", MD: "Moldova", MK: "North Macedonia", MT: "Malta", NL: "Netherlands", NO: "Norway", PL: "Poland",
  PT: "Portugal", RO: "Romania", SE: "Sweden", SI: "Slovenia", SK: "Slovakia", TR: "Türkiye",
};
export const countryName = (c: string) => COUNTRY[c] ?? c;

const VALUE_STEPS = [0, 100_000, 300_000, 1_000_000, 5_000_000];
const CAD_STEPS: (number | null)[] = [null, 12, 6, 3];

export default function FilterRail({ facets, total }: { facets: Facets; total: number }) {
  const { filters: f, patch, setFilters, ds, shortlist } = useStore();
  const [cq, setCq] = useState("");
  const [collapsed, setCollapsed] = useState(true);
  const n = activeFilterCount(f);

  const countries = useMemo(
    () =>
      [...new Set(ds.tenders.map((t) => t.c))]
        .map((c) => [c, facets.country.get(c) ?? 0] as const)
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
        .filter(([c]) => !cq || `${c} ${countryName(c)}`.toLowerCase().includes(cq.toLowerCase())),
    [ds, facets.country, cq],
  );
  const toggle = (k: "countries" | "groups" | "signals" | "conf", v: string) =>
    patch({ [k]: f[k].includes(v) ? f[k].filter((x) => x !== v) : [...f[k], v] });

  return (
    <aside className={`rail${collapsed ? " collapsed" : ""}`} aria-label="Filters">
      <div className="rail-head">
        <h2 style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <Funnel size={15} aria-hidden /> Filters{" "}
          {n > 0 && (
            <span className="badge" style={{ ["--lens" as string]: "var(--primary)" }}>
              {n} active
            </span>
          )}
        </h2>
        <div style={{ display: "flex", gap: 4 }}>
          <button className="link-btn" onClick={() => setFilters(EMPTY_FILTERS)} disabled={!n} aria-label="Reset all filters">
            <ArrowCounterClockwise size={12} aria-hidden /> Reset
          </button>
          <button className="link-btn mobile-only" onClick={() => setCollapsed((c) => !c)} aria-expanded={!collapsed}>
            {collapsed ? "Show" : "Hide"}
          </button>
        </div>
      </div>
      <p className="helper" style={{ margin: "0 4px 10px" }}>
        <b className="num" style={{ color: "var(--text)" }}>{total.toLocaleString("en")}</b> of {ds.tenders.length.toLocaleString("en")} predicted calls match.
        Counts show what each option would add.
      </p>

      <div className="facet">
        <h3>
          Chance of a call in 12 months
          {f.pMin > 0 && <button className="link-btn clear" onClick={() => patch({ pMin: 0 })}>Clear</button>}
        </h3>
        <div className="range">
          <input type="range" min={0} max={0.95} step={0.05} value={f.pMin} aria-label="Minimum chance of a call" onChange={(e) => patch({ pMin: +e.target.value })} />
          <output>≥ {Math.round(f.pMin * 100)}%</output>
        </div>
      </div>

      <div className="facet">
        <h3>
          Current supplier keeps the contract
          {f.keepMax < 1 && <button className="link-btn clear" onClick={() => patch({ keepMax: 1 })}>Clear</button>}
        </h3>
        <div className="range">
          <input type="range" min={0.05} max={1} step={0.05} value={f.keepMax} aria-label="Maximum chance the incumbent keeps" onChange={(e) => patch({ keepMax: +e.target.value })} />
          <output>≤ {Math.round(f.keepMax * 100)}%</output>
        </div>
        <p className="helper">Lower means a more open field. Calls without a known incumbent always pass.</p>
      </div>

      <div className="facet">
        <h3>How often the buyer calls in this group</h3>
        <div className="chips" role="group" aria-label="Buying cycle">
          {CAD_STEPS.map((c) => (
            <button key={String(c)} className="chip" aria-pressed={f.cadMax === c} onClick={() => patch({ cadMax: c })}>
              {c == null ? "Any" : `≤ every ${c} mo`}
            </button>
          ))}
        </div>
        <p className="helper">From the buyer's own call history (the buying-cycle signal).</p>
      </div>

      <div className="facet">
        <h3>
          Country
          {f.countries.length > 0 && <button className="link-btn clear" onClick={() => patch({ countries: [] })}>Clear {f.countries.length}</button>}
        </h3>
        <input className="mini-input" placeholder="Find a country" aria-label="Find a country" value={cq} onChange={(e) => setCq(e.target.value)} />
        <div className="checklist">
          {countries.map(([c, k]) => (
            <label key={c} className={`check${k === 0 && !f.countries.includes(c) ? " zero" : ""}`}>
              <input type="checkbox" checked={f.countries.includes(c)} onChange={() => toggle("countries", c)} />
              <span className="label">
                <span className="mono" style={{ fontSize: 13, color: "var(--muted)", marginRight: 6 }}>{c}</span>
                {countryName(c)}
              </span>
              <span className="count">{k}</span>
            </label>
          ))}
        </div>
      </div>

      <div className="facet">
        <h3>
          Product group (CPV)
          {f.groups.length > 0 && <button className="link-btn clear" onClick={() => patch({ groups: [] })}>Clear {f.groups.length}</button>}
        </h3>
        <div className="checklist" style={{ maxHeight: 280 }}>
          {ds.meta.groups.map(([g, label]) => {
            const k = facets.group.get(g) ?? 0;
            return (
              <label key={g} className={`check${k === 0 && !f.groups.includes(g) ? " zero" : ""}`} title={`${g} ${label}`}>
                <input type="checkbox" checked={f.groups.includes(g)} onChange={() => toggle("groups", g)} />
                <span className="label">
                  <span className="mono" style={{ fontSize: 13, color: "var(--muted)", marginRight: 6 }}>{g === "any" ? "—" : g}</span>
                  {label}
                </span>
                <span className="count">{k}</span>
              </label>
            );
          })}
        </div>
      </div>

      <div className="facet">
        <h3>
          Must show these signals
          {f.signals.length > 0 && <button className="link-btn clear" onClick={() => patch({ signals: [] })}>Clear</button>}
        </h3>
        <div className="chips">
          {Object.keys(ds.meta.signalKinds).map((s) => (
            <button key={s} className="chip" aria-pressed={f.signals.includes(s)} onClick={() => toggle("signals", s)}>
              {SIGNAL_LABEL[s] ?? s} <span className="count">{facets.signal.get(s) ?? 0}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="facet">
        <h3>Quality of the drafted call brief</h3>
        <div className="chips">
          {["high", "medium", "low", "none"].map((c) => (
            <button key={c} className="chip" aria-pressed={f.conf.includes(c)} onClick={() => toggle("conf", c)}>
              {c === "none" ? "No brief" : c} <span className="count">{facets.conf.get(c) ?? 0}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="facet">
        <h3>Estimated value at least</h3>
        <div className="chips">
          {VALUE_STEPS.map((v) => (
            <button key={v} className="chip" aria-pressed={f.valueMin === v} onClick={() => patch({ valueMin: v })}>
              {v === 0 ? "Any" : eur(v)}
            </button>
          ))}
        </div>
      </div>

      <div className="facet">
        <h3>Expected window</h3>
        {f.months ? (
          <p className="helper" style={{ marginTop: 0 }}>
            Overlaps {monthLabel(f.months[0])}
            {f.months[1] !== f.months[0] && ` – ${monthLabel(f.months[1])}`}{" "}
            <button className="link-btn" onClick={() => patch({ months: null })}>Clear</button>
          </p>
        ) : (
          <p className="helper" style={{ marginTop: 0 }}>Click a month in the timeline; shift-click to extend.</p>
        )}
      </div>

      <div className="facet">
        <label className="toggle">
          Early warnings only
          <input type="checkbox" className="switch" checked={f.ewOnly} onChange={(e) => patch({ ewOnly: e.target.checked })} />
        </label>
        <label className="toggle">
          Announced in a PIN
          <input type="checkbox" className="switch" checked={f.pinOnly} onChange={(e) => patch({ pinOnly: e.target.checked })} />
        </label>
        <label className="toggle">
          My shortlist ({shortlist.size})
          <input type="checkbox" className="switch" checked={f.shortlistOnly} onChange={(e) => patch({ shortlistOnly: e.target.checked })} />
        </label>
      </div>
    </aside>
  );
}
