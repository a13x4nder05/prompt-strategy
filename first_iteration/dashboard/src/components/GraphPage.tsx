import { useCallback, useMemo, useState } from "react";
import { ArrowSquareOut, Crosshair, Factory, ListBullets, Plus, Target } from "@phosphor-icons/react";
import type { NodeLabel } from "../data";
import { useStore, type Focus } from "../store";
import { pct } from "../model";
import ForceGraph, { EDGE_LABEL, focusOf, NODE_META, NODE_ORDER, shapePath, type SNode } from "./ForceGraph";
import { LensBadge } from "./ui";

export default function GraphPage() {
  const { ds, focus, openGraph, select, setView, openCompany } = useStore();
  const f: Focus = focus ?? { kind: "t", i: 0 };
  const [hidden, setHidden] = useState<Set<NodeLabel>>(new Set());
  const [sel, setSel] = useState<SNode | null>(null);
  const [graph, setGraph] = useState<{ nodes: SNode[]; links: { s: string; d: string; type: string }[] }>({ nodes: [], links: [] });
  const [expandReq, setExpandReq] = useState<{ id: string; n: number } | null>(null);
  const [showList, setShowList] = useState(false);
  const onGraph = useCallback((nodes: SNode[], links: { s: string; d: string; type: string }[]) => setGraph({ nodes, links }), []);

  const counts = useMemo(() => {
    const m = new Map<NodeLabel, number>();
    for (const n of graph.nodes) m.set(n.label, (m.get(n.label) ?? 0) + 1);
    return m;
  }, [graph]);

  const title = useMemo(() => {
    if (f.kind === "t") {
      const t = ds.tenders[f.i];
      return { kind: "Predicted tender", name: t.bn, sub: `${t.c} · ${t.g} ${ds.groupLabel.get(t.g) ?? ""}` };
    }
    if (f.kind === "b") {
      const t = ds.tenders.find((x) => x.bi === f.i)!;
      return { kind: "Buyer", name: t.bn, sub: `${t.c} · ${t.bN} predicted call${t.bN > 1 ? "s" : ""}` };
    }
    const c = ds.feed.companies[f.i];
    return { kind: "Company", name: c.name, sub: `${ds.feed.byCompany.get(f.i)?.length ?? 0} tenders in its feed${c.eudamed ? " · EUDAMED-registered" : ""}` };
  }, [ds, f]);

  const selNeighbors = useMemo(() => {
    if (!sel) return [];
    const byId = new Map(graph.nodes.map((n) => [n.id, n]));
    return graph.links
      .filter((l) => l.s === sel.id || l.d === sel.id)
      .map((l) => ({ dir: l.s === sel.id ? "out" : "in", type: l.type, n: byId.get(l.s === sel.id ? l.d : l.s)! }))
      .filter((x) => x.n);
  }, [sel, graph]);

  const selFocus = sel ? focusOf(ds, sel) : null;
  const selTender = sel?.ti != null ? ds.tenders[sel.ti] : null;

  return (
    <div className="graph-page">
      <section className="panel graph-main" style={{ minHeight: 0, position: "relative" }} aria-label="Knowledge graph">
        <ForceGraph focus={f} hidden={hidden} selectedId={sel?.id} onSelectNode={setSel} onGraph={onGraph} expandRequest={expandReq} />
        <div className="graph-legend" role="group" aria-label="Show or hide node types">
          {NODE_ORDER.filter((l) => counts.get(l)).map((l) => {
            const on = !hidden.has(l);
            return (
              <button
                key={l}
                className="legend-btn"
                aria-pressed={on}
                onClick={() =>
                  setHidden((h) => {
                    const n = new Set(h);
                    if (n.has(l)) n.delete(l);
                    else n.add(l);
                    return n;
                  })
                }
              >
                <svg width={12} height={12} viewBox="-7 -7 14 14" aria-hidden>
                  {NODE_META[l].shape === "circle" ? <circle r={5} fill={NODE_META[l].color} /> : <path d={shapePath(NODE_META[l].shape, 4.5)} fill={NODE_META[l].color} />}
                </svg>
                {NODE_META[l].label} <span className="num muted">{counts.get(l)}</span>
              </button>
            );
          })}
          <span className="legend-btn" style={{ cursor: "default" }} aria-hidden>
            <svg width={22} height={8}>
              <line x1={0} x2={22} y1={4} y2={4} stroke="var(--edge)" strokeDasharray="4 3" strokeWidth={1.5} />
            </svg>
            predicted link
          </span>
        </div>
      </section>

      <div className="graph-side">
        <section className="panel">
          <div className="section-title" style={{ marginTop: 0 }}>
            <Crosshair size={12} style={{ verticalAlign: -1 }} aria-hidden /> Focus · {title.kind}
          </div>
          <div style={{ fontWeight: 600, fontSize: 15 }}>{title.name}</div>
          <div className="muted" style={{ fontSize: 12.5 }}>
            {title.sub}
          </div>
          <p className="helper">
            Drag to pan, scroll to zoom, drag a node to move it. Double-click a tender, buyer or company (dashed ring) to grow the graph from it. Use the search bar to focus on another buyer or company.
          </p>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 8 }}>
            {f.kind === "t" && (
              <>
                <button className="btn" onClick={() => openGraph({ kind: "b", i: ds.tenders[f.i].bi })}>
                  <Target size={14} aria-hidden /> Focus the buyer
                </button>
                <button
                  className="btn"
                  onClick={() => {
                    select(f.i);
                    setView("explore");
                  }}
                >
                  <ArrowSquareOut size={14} aria-hidden /> Open call details
                </button>
              </>
            )}
            {f.kind === "c" && (
              <button className="btn" onClick={() => openCompany(f.i)}>
                <Factory size={14} aria-hidden /> Company view
              </button>
            )}
          </div>
        </section>

        <section className="panel" aria-live="polite">
          <div className="section-title" style={{ marginTop: 0 }}>
            Selected node
          </div>
          {!sel ? (
            <p className="helper" style={{ margin: 0 }}>
              Click a node to see its links here.
            </p>
          ) : (
            <>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <svg width={14} height={14} viewBox="-7 -7 14 14" aria-hidden>
                  {NODE_META[sel.label].shape === "circle" ? <circle r={6} fill={NODE_META[sel.label].color} /> : <path d={shapePath(NODE_META[sel.label].shape, 5)} fill={NODE_META[sel.label].color} />}
                </svg>
                <span className="muted" style={{ fontSize: 12 }}>
                  {NODE_META[sel.label].label}
                </span>
              </div>
              <div style={{ fontWeight: 600, marginTop: 2 }}>{sel.name}</div>
              {selTender && (
                <div style={{ marginTop: 6, display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  {selTender.lens.map((l) => (
                    <LensBadge key={l} lens={l} pre={selTender.pre} />
                  ))}
                  <span className="num" style={{ fontSize: 12 }}>
                    call {pct(selTender.p12)}
                  </span>
                </div>
              )}
              {sel.label === "Notice" && typeof sel.a.url === "string" && (
                <a href={sel.a.url} target="_blank" rel="noreferrer" style={{ fontSize: 13 }}>
                  {String(sel.a.notice_kind ?? "notice")} of {String(sel.a.date ?? "")} <ArrowSquareOut size={11} aria-hidden />
                </a>
              )}
              {sel.label === "Context" && typeof sel.a.text === "string" && <p style={{ fontSize: 13, margin: "6px 0 0" }}>{sel.a.text}</p>}
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 10 }}>
                {selFocus && (
                  <button className="btn" onClick={() => setExpandReq({ id: sel.id, n: Date.now() })}>
                    <Plus size={14} aria-hidden /> Expand here
                  </button>
                )}
                {selFocus && sel.id !== graph.nodes.find((n) => n.ring === 0)?.id && (
                  <button className="btn" onClick={() => (setSel(null), openGraph(selFocus))}>
                    <Target size={14} aria-hidden /> Make focus
                  </button>
                )}
                {selTender && (
                  <button
                    className="btn"
                    onClick={() => {
                      select(selTender.i);
                      setView("explore");
                    }}
                  >
                    <ArrowSquareOut size={14} aria-hidden /> Call details
                  </button>
                )}
                {sel.label === "Company" && selFocus && (
                  <button className="btn" onClick={() => openCompany(selFocus.i)}>
                    <Factory size={14} aria-hidden /> Company view
                  </button>
                )}
              </div>
              {selNeighbors.length > 0 && (
                <>
                  <div className="section-title">Links in view ({selNeighbors.length})</div>
                  <ul style={{ listStyle: "none", padding: 0, margin: 0, display: "flex", flexDirection: "column", gap: 4, fontSize: 12.5 }}>
                    {selNeighbors.slice(0, 30).map((x, k) => (
                      <li key={k} style={{ display: "flex", gap: 6, alignItems: "baseline" }}>
                        <span className="muted" style={{ whiteSpace: "nowrap", fontSize: 11.5 }}>
                          {x.dir === "out" ? EDGE_LABEL[x.type] : `← ${EDGE_LABEL[x.type]}`}
                        </span>
                        <button className="link-btn" style={{ textAlign: "left", padding: 0, color: "var(--text)" }} onClick={() => setSel(x.n)}>
                          {x.n.name}
                        </button>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </>
          )}
        </section>

        <section className="panel">
          <button className="btn" aria-expanded={showList} onClick={() => setShowList((s) => !s)} style={{ alignSelf: "flex-start" }}>
            <ListBullets size={14} aria-hidden /> {showList ? "Hide" : "Show"} all {graph.nodes.length} nodes as a list
          </button>
          {showList && (
            <div style={{ marginTop: 8 }}>
              {NODE_ORDER.filter((l) => counts.get(l)).map((l) => (
                <div key={l}>
                  <div className="section-title">{NODE_META[l].label}</div>
                  <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12.5 }}>
                    {graph.nodes
                      .filter((n) => n.label === l)
                      .map((n) => (
                        <li key={n.id}>
                          <button className="link-btn" style={{ padding: 0, textAlign: "left", color: "var(--text)" }} onClick={() => setSel(n)}>
                            {n.name}
                          </button>
                        </li>
                      ))}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
