import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { ArrowLeft, ArrowSquareOut, Factory, Globe, Graph } from "@phosphor-icons/react";
import { useStore, type Focus } from "../store";
import { buildFlow, buildOverview, type FModel } from "../flowModel";
import { LENSES } from "../data";
import { LENS_META } from "../model";
import { useFiltered } from "./ExploreView";
import { LensIcon } from "./ui";
import FlowGraph from "./FlowGraph";

export default function GraphPage() {
  const { ds, focus, openGraph, select, setView, openCompany, filters, patch } = useStore();
  const f: Focus = focus ?? { kind: "o", i: 0 };
  const [asyncModel, setModel] = useState<FModel | null>(null);
  // overview: countries -> buyers -> deals, for the calls the filters keep
  const { rows } = useFiltered();
  const [selC, setSelC] = useState<Set<string>>(new Set());
  const [selB, setSelB] = useState<Set<number>>(new Set());
  const toggleCountry = useCallback(
    (c: string) =>
      setSelC((s) => {
        const n = new Set(s);
        if (n.has(c)) n.delete(c);
        else n.add(c);
        setSelB((b) => new Set([...b].filter((bi) => !n.size || n.has(ds.tenders.find((t) => t.bi === bi)?.c ?? ""))));
        return n;
      }),
    [ds],
  );
  const toggleBuyer = useCallback(
    (bi: number) =>
      setSelB((s) => {
        const n = new Set(s);
        if (n.has(bi)) n.delete(bi);
        else n.add(bi);
        return n;
      }),
    [],
  );
  const overview = useMemo(
    () => (f.kind === "o" ? buildOverview(ds, rows, { countries: selC, buyers: selB, toggleCountry, toggleBuyer }) : null),
    [f.kind, ds, rows, selC, selB, toggleCountry, toggleBuyer],
  );
  const model = f.kind === "o" ? overview : asyncModel;
  const [err, setErr] = useState<string | null>(null);
  const history = useRef<Focus[]>([]);
  const prev = useRef<Focus | null>(null);

  useEffect(() => {
    if (f.kind === "o") return;
    let live = true;
    setErr(null);
    setModel(null);
    buildFlow(ds, f).then(
      (m) => live && setModel(m),
      (e: Error) => live && setErr(e.message),
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ds, f.kind, f.i]);

  const go = (n: Focus) => {
    if (prev.current) history.current.push(prev.current);
    openGraph(n);
  };
  useEffect(() => {
    prev.current = f;
  }, [f]);
  const back = () => {
    const p = history.current.pop();
    if (p) {
      prev.current = null;
      openGraph(p);
    }
  };

  const kindLabel = f.kind === "o" ? "Overview" : f.kind === "t" ? "Predicted call" : f.kind === "b" ? "Buyer" : "Company";
  return (
    <div className="graph-page">
      <div className="graph-bar">
        <button className="btn" onClick={back} disabled={!history.current.length} aria-label="Back to the previous focus">
          <ArrowLeft size={16} aria-hidden /> Back
        </button>
        <div style={{ minWidth: 0 }}>
          <div className="graph-kicker">
            <Graph size={14} aria-hidden /> Knowledge graph · {kindLabel}
          </div>
          <h2 className="graph-title">
            {model?.title ?? "…"} <span className="muted">{model?.subtitle}</span>
          </h2>
        </div>
        <div className="graph-legend-line" aria-label="How to read the graph">
          <span>
            <svg width="34" height="10" aria-hidden>
              <path d="M1,5 H33" stroke="var(--edge)" strokeWidth="2" />
            </svg>
            Fact from published notices
          </span>
          <span>
            <svg width="34" height="10" aria-hidden>
              <path d="M1,5 H33" stroke="var(--edge)" strokeWidth="2" strokeDasharray="5 4" />
            </svg>
            Model prediction
          </span>
          <span className="muted">Hover a card to trace its links · click a name to put it at the centre</span>
        </div>
        <div style={{ display: "flex", gap: 8, marginLeft: "auto", flexWrap: "wrap" }}>
          {f.kind === "o" ? (
            <div className="graph-tools" role="group" aria-label="Deal types shown">
              {LENSES.map((l) => (
                <button
                  key={l}
                  className="chip"
                  aria-pressed={filters.lenses.includes(l)}
                  style={{ "--lens": LENS_META[l].color } as CSSProperties}
                  onClick={() => patch({ lenses: filters.lenses.includes(l) ? filters.lenses.filter((x) => x !== l) : [...filters.lenses, l] })}
                >
                  <LensIcon lens={l} size={13} /> {LENS_META[l].label}
                </button>
              ))}
              {(selC.size > 0 || selB.size > 0) && (
                <button
                  className="btn"
                  onClick={() => {
                    setSelC(new Set());
                    setSelB(new Set());
                  }}
                >
                  Clear selection
                </button>
              )}
            </div>
          ) : (
            <button className="btn" onClick={() => go({ kind: "o", i: 0 })}>
              <Globe size={16} aria-hidden /> All countries
            </button>
          )}
          {f.kind === "t" && (
            <button
              className="btn primary"
              onClick={() => {
                select(f.i);
                setView("explore");
              }}
            >
              <ArrowSquareOut size={16} aria-hidden /> Call details
            </button>
          )}
          {f.kind === "c" && (
            <button className="btn primary" onClick={() => openCompany(f.i)}>
              <Factory size={16} aria-hidden /> Company view
            </button>
          )}
        </div>
      </div>
      <div className="graph-canvas">
        {err ? (
          <div className="empty" role="alert">
            <b style={{ color: "var(--text)" }}>The graph could not be loaded</b>
            <span>{err}. Rerun <code>python run.py dashboard_data</code> and reload.</span>
          </div>
        ) : !model ? (
          <div className="loading" role="status">
            <div className="spinner" />
          </div>
        ) : (
          <FlowGraph key={f.kind === "o" ? "overview" : `${f.kind}${f.i}`} model={model} onFocus={go} />
        )}
      </div>
    </div>
  );
}
