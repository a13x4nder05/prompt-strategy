import { useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowSquareOut, Factory, Graph } from "@phosphor-icons/react";
import { useStore, type Focus } from "../store";
import { buildFlow, type FModel } from "../flowModel";
import FlowGraph from "./FlowGraph";

export default function GraphPage() {
  const { ds, focus, openGraph, select, setView, openCompany } = useStore();
  const f: Focus = focus ?? { kind: "t", i: 0 };
  const [model, setModel] = useState<FModel | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const history = useRef<Focus[]>([]);
  const prev = useRef<Focus | null>(null);

  useEffect(() => {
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

  const kindLabel = f.kind === "t" ? "Predicted call" : f.kind === "b" ? "Buyer" : "Company";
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
        <div style={{ display: "flex", gap: 8, marginLeft: "auto" }}>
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
          <FlowGraph key={`${f.kind}${f.i}`} model={model} onFocus={go} />
        )}
      </div>
    </div>
  );
}
