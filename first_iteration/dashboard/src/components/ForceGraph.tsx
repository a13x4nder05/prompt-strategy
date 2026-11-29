import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY, type Simulation, type SimulationLinkDatum, type SimulationNodeDatum } from "d3-force";
import { select } from "d3-selection";
import "d3-transition";
import { zoom as d3zoom, zoomIdentity, type ZoomBehavior, type ZoomTransform } from "d3-zoom";
import { ArrowsOut, Minus, Plus, ArrowCounterClockwise } from "@phosphor-icons/react";
import type { Dataset, GEdge, GNode, NodeLabel } from "../data";
import { loadShard } from "../data";
import { useStore, type Focus } from "../store";
import { pct } from "../model";
import { useSize } from "./Charts";
import { useTooltip } from "./ui";

export const NODE_META: Record<NodeLabel, { label: string; color: string; r: number; shape: "circle" | "square" | "diamond" | "triangle" | "hex" }> = {
  PredictedTender: { label: "Predicted tender", color: "var(--node-tender)", r: 9, shape: "circle" },
  Buyer: { label: "Buyer", color: "var(--node-buyer)", r: 10, shape: "square" },
  Company: { label: "Company", color: "var(--node-company)", r: 7, shape: "circle" },
  Signal: { label: "Signal", color: "var(--node-signal)", r: 6, shape: "diamond" },
  Notice: { label: "Notice (evidence)", color: "var(--node-notice)", r: 4, shape: "square" },
  Context: { label: "Context", color: "var(--node-context)", r: 6, shape: "triangle" },
  CPV: { label: "CPV group", color: "var(--node-cpv)", r: 7, shape: "hex" },
  Region: { label: "Region", color: "var(--node-region)", r: 5, shape: "circle" },
  Amount: { label: "Value range", color: "var(--node-amount)", r: 5, shape: "hex" },
};
export const NODE_ORDER = Object.keys(NODE_META) as NodeLabel[];

export const EDGE_LABEL: Record<string, string> = {
  ISSUES: "issues",
  TRIGGERED_BY: "triggered by",
  EVIDENCED_BY: "evidenced by",
  INCUMBENT_OF: "incumbent of",
  LIKELY_WINS: "likely wins",
  RELEVANT_TO: "fits",
  BOUGHT_FROM: "bought from",
  HAS_CONTEXT: "context",
  FUNDED_BY: "funded by",
  IN_CPV: "in CPV",
  LOCATED_IN: "located in",
  HAS_AMOUNT: "value",
};
const PREDICTED = new Set(["LIKELY_WINS", "RELEVANT_TO"]);

export interface SNode extends SimulationNodeDatum, GNode {
  ring: number; // hops from focus, used for layout and labels
  ti?: number; // tender index when the node is a predicted tender
}
interface SLink extends SimulationLinkDatum<SNode> {
  key: string;
  type: string;
  a: Record<string, unknown> | null;
}

const buyerIdOf = (tenderId: string) => `B|${tenderId.slice(2, tenderId.lastIndexOf("#"))}`;

// ---------- building ego networks from shards and the feed ----------
type Part = { nodes: GNode[]; edges: GEdge[] };

async function egoTender(ds: Dataset, ti: number): Promise<Part> {
  const t = ds.tenders[ti];
  const sh = await loadShard(t.bi);
  const byId = new Map(sh.nodes.map((n) => [n.id, n]));
  const keep: GEdge[] = [];
  const rel = sh.edges.filter((e) => e.s === t.id || e.d === t.id);
  const take = (type: string, k: number, score?: (e: GEdge) => number) => {
    let es = rel.filter((e) => e.type === type);
    if (score) es = es.sort((a, b) => score(b) - score(a));
    keep.push(...es.slice(0, k));
  };
  take("ISSUES", 1);
  take("TRIGGERED_BY", 12);
  take("INCUMBENT_OF", 1);
  take("LIKELY_WINS", 5, (e) => Number(e.a?.p_win ?? 0));
  take("RELEVANT_TO", 5, (e) => Number(e.a?.relevance ?? 0));
  take("IN_CPV", 1);
  take("HAS_AMOUNT", 1);
  take("HAS_CONTEXT", 3);
  const sigs = new Set(keep.filter((e) => e.type === "TRIGGERED_BY").map((e) => e.d));
  const ev = sh.edges.filter((e) => e.type === "EVIDENCED_BY" && sigs.has(e.s));
  const perSig = new Map<string, number>();
  for (const e of ev) {
    const n = perSig.get(e.s) ?? 0;
    if (n < 2) keep.push(e);
    perSig.set(e.s, n + 1);
  }
  const bid = buyerIdOf(t.id);
  keep.push(...sh.edges.filter((e) => e.type === "LOCATED_IN" && e.s === bid).slice(0, 1));
  const ids = new Set(keep.flatMap((e) => [e.s, e.d]));
  ids.add(t.id);
  return { nodes: [...ids].map((i) => byId.get(i)).filter(Boolean) as GNode[], edges: keep };
}

async function egoBuyer(ds: Dataset, bi: number): Promise<Part> {
  const sh = await loadShard(bi);
  const t0 = ds.tenders.find((t) => t.bi === bi)!;
  const bid = buyerIdOf(t0.id);
  const byId = new Map(sh.nodes.map((n) => [n.id, n]));
  const keep: GEdge[] = [];
  const issues = sh.edges.filter((e) => e.type === "ISSUES" && e.s === bid);
  keep.push(...issues);
  const tids = new Set(issues.map((e) => e.d));
  keep.push(...sh.edges.filter((e) => e.type === "INCUMBENT_OF" && tids.has(e.d)));
  keep.push(...sh.edges.filter((e) => e.type === "IN_CPV" && tids.has(e.s)));
  keep.push(
    ...sh.edges
      .filter((e) => e.type === "BOUGHT_FROM" && e.s === bid)
      .sort((a, b) => Number(b.a?.wins ?? 0) - Number(a.a?.wins ?? 0))
      .slice(0, 12),
  );
  keep.push(...sh.edges.filter((e) => (e.type === "FUNDED_BY" || e.type === "LOCATED_IN") && e.s === bid));
  const ids = new Set(keep.flatMap((e) => [e.s, e.d]));
  ids.add(bid);
  return { nodes: [...ids].map((i) => byId.get(i)).filter(Boolean) as GNode[], edges: keep };
}

function egoCompany(ds: Dataset, ci: number, k = 18): Part {
  const c = ds.feed.companies[ci];
  const cid = c.key ?? `CN|${c.name}`;
  const rows = (ds.feed.byCompany.get(ci) ?? []).slice().sort((a, b) => (ds.feed.own[b] ? 1 : 0) - (ds.feed.own[a] ? 1 : 0) || (ds.feed.ev[b] ?? 0) - (ds.feed.ev[a] ?? 0)).slice(0, k);
  const nodes: GNode[] = [{ id: cid, label: "Company", name: c.name, a: { eudamed_registered: c.eudamed } }];
  const edges: GEdge[] = [];
  const seenB = new Set<string>();
  for (const r of rows) {
    const t = ds.tenders[ds.feed.t[r]];
    nodes.push({ id: t.id, label: "PredictedTender", name: `${t.bn}: ${t.g} ${ds.groupLabel.get(t.g) ?? ""}`, a: { deal_type: t.dt, p_call_12m: t.p12 } });
    edges.push({ s: cid, type: ds.feed.own[r] ? "INCUMBENT_OF" : "RELEVANT_TO", d: t.id, a: ds.feed.own[r] ? { p_keep: t.keep } : { relevance: ds.feed.rel[r] } });
    const bid = buyerIdOf(t.id);
    if (!seenB.has(bid)) {
      nodes.push({ id: bid, label: "Buyer", name: t.bn, a: { country: t.c } });
      seenB.add(bid);
    }
    edges.push({ s: bid, type: "ISSUES", d: t.id, a: null });
  }
  return { nodes, edges };
}

export async function egoFor(ds: Dataset, f: Focus): Promise<Part> {
  if (f.kind === "t") return egoTender(ds, f.i);
  if (f.kind === "b") return egoBuyer(ds, f.i);
  return egoCompany(ds, f.i);
}

export function focusId(ds: Dataset, f: Focus): string {
  if (f.kind === "t") return ds.tenders[f.i].id;
  if (f.kind === "b") return buyerIdOf(ds.tenders.find((t) => t.bi === f.i)!.id);
  const c = ds.feed.companies[f.i];
  return c.key ?? `CN|${c.name}`;
}

/** Which focus a node can be expanded as. */
export function focusOf(ds: Dataset, n: GNode): Focus | null {
  if (n.label === "PredictedTender") {
    const t = ds.tenders.find((x) => x.id === n.id);
    return t ? { kind: "t", i: t.i } : null;
  }
  if (n.label === "Buyer") {
    const t = ds.tenders.find((x) => buyerIdOf(x.id) === n.id);
    return t ? { kind: "b", i: t.bi } : null;
  }
  if (n.label === "Company") {
    const ci = ds.feed.companyByName.get(n.name);
    return ci == null ? null : { kind: "c", i: ci };
  }
  return null;
}

function shapePath(shape: string, r: number): string {
  switch (shape) {
    case "square":
      return `M${-r},${-r}h${2 * r}v${2 * r}h${-2 * r}z`;
    case "diamond":
      return `M0,${-r * 1.3}L${r * 1.3},0L0,${r * 1.3}L${-r * 1.3},0z`;
    case "triangle":
      return `M0,${-r * 1.2}L${r * 1.1},${r * 0.8}L${-r * 1.1},${r * 0.8}z`;
    case "hex": {
      const p = Array.from({ length: 6 }, (_, k) => {
        const a = (Math.PI / 3) * k + Math.PI / 6;
        return `${(Math.cos(a) * r * 1.1).toFixed(2)},${(Math.sin(a) * r * 1.1).toFixed(2)}`;
      });
      return `M${p.join("L")}z`;
    }
    default:
      return "";
  }
}

const trunc = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

export interface ForceGraphProps {
  focus: Focus;
  compact?: boolean;
  hidden?: Set<NodeLabel>;
  selectedId?: string | null;
  onSelectNode?: (n: SNode | null) => void;
  onGraph?: (nodes: SNode[], links: { s: string; d: string; type: string }[]) => void;
  expandRequest?: { id: string; n: number } | null;
  resetKey?: number;
}

export default function ForceGraph({ focus, compact, hidden, selectedId, onSelectNode, onGraph, expandRequest, resetKey }: ForceGraphProps) {
  const { ds, select: selectTender, theme } = useStore();
  const [wrap, size] = useSize<HTMLDivElement>();
  const svgRef = useRef<SVGSVGElement>(null);
  const simRef = useRef<Simulation<SNode, SLink> | null>(null);
  const nodesRef = useRef<Map<string, SNode>>(new Map());
  const linksRef = useRef<Map<string, SLink>>(new Map());
  const [, setTick] = useState(0);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [transform, setTransform] = useState<ZoomTransform>(zoomIdentity);
  const zoomRef = useRef<ZoomBehavior<SVGSVGElement, unknown> | null>(null);
  const tip = useTooltip();
  const rootId = useMemo(() => focusId(ds, focus), [ds, focus]);
  const expanded = useRef<Set<string>>(new Set());
  const autoFit = useRef(false);
  const fitRef = useRef<() => void>(() => {});

  const rerender = useCallback(() => setTick((k) => k + 1), []);

  const merge = useCallback(
    (part: Part, origin: string | null) => {
      const N = nodesRef.current;
      const L = linksRef.current;
      const o = origin ? N.get(origin) : null;
      const ring = (o?.ring ?? 0) + 1;
      for (const n of part.nodes) {
        if (N.has(n.id)) continue;
        if (N.size > 420) break;
        const ang = Math.random() * Math.PI * 2;
        const t = n.label === "PredictedTender" ? ds.tenders.find((x) => x.id === n.id) : undefined;
        N.set(n.id, { ...n, ring: n.id === origin ? 0 : ring, ti: t?.i, x: (o?.x ?? 0) + Math.cos(ang) * 40, y: (o?.y ?? 0) + Math.sin(ang) * 40 });
      }
      for (const e of part.edges) {
        const key = `${e.s}|${e.type}|${e.d}`;
        if (L.has(key) || !N.has(e.s) || !N.has(e.d)) continue;
        L.set(key, { key, source: e.s as unknown as SNode, target: e.d as unknown as SNode, type: e.type, a: e.a });
      }
    },
    [ds],
  );

  const restart = useCallback(
    (alpha = 0.9) => {
      const nodes = [...nodesRef.current.values()];
      const links = [...linksRef.current.values()];
      const root = nodesRef.current.get(rootId);
      if (root) {
        root.fx = 0;
        root.fy = 0;
        root.ring = 0;
      }
      let sim = simRef.current;
      if (!sim) {
        sim = forceSimulation<SNode, SLink>()
          .force("charge", forceManyBody<SNode>().strength((n) => (n.label === "Notice" ? -40 : n.label === "Signal" ? -90 : -220)))
          .force("collide", forceCollide<SNode>().radius((n) => NODE_META[n.label].r + 6))
          .force("x", forceX<SNode>(0).strength(0.03))
          .force("y", forceY<SNode>(0).strength(0.03))
          .alphaDecay(0.035);
        let raf = 0;
        sim.on("tick", () => {
          if (autoFit.current && sim!.alpha() < 0.12) {
            autoFit.current = false;
            fitRef.current();
          }
          if (!raf)
            raf = requestAnimationFrame(() => {
              raf = 0;
              rerender();
            });
        });
        simRef.current = sim;
      }
      sim.nodes(nodes);
      sim.force(
        "link",
        forceLink<SNode, SLink>(links)
          .id((n) => n.id)
          .distance((l) => (l.type === "EVIDENCED_BY" ? 34 : l.type === "TRIGGERED_BY" ? 60 : l.type === "BOUGHT_FROM" ? 110 : 90))
          .strength((l) => (l.type === "EVIDENCED_BY" ? 0.9 : 0.5)),
      );
      autoFit.current = true;
      sim.alpha(alpha).restart();
      onGraph?.(nodes, links.map((l) => ({ s: (l.source as SNode).id, d: (l.target as SNode).id, type: l.type })));
    },
    [rootId, rerender, onGraph],
  );

  // (re)build on focus change
  useEffect(() => {
    let live = true;
    nodesRef.current = new Map();
    linksRef.current = new Map();
    expanded.current = new Set([rootId]);
    simRef.current?.stop();
    simRef.current = null;
    setLoading(true);
    setErr(null);
    egoFor(ds, focus).then(
      (part) => {
        if (!live) return;
        merge(part, null);
        // a second ring for the company and buyer views: the incumbents and supplier hubs are already there
        restart(1);
        setLoading(false);
      },
      (e: Error) => live && (setErr(e.message), setLoading(false)),
    );
    return () => {
      live = false;
      simRef.current?.stop();
    };
  }, [ds, focus, rootId, merge, restart, resetKey]);

  const expand = useCallback(
    async (n: SNode) => {
      if (expanded.current.has(n.id)) return;
      const f = focusOf(ds, n);
      if (!f) return;
      expanded.current.add(n.id);
      try {
        const part = await egoFor(ds, f.kind === "c" ? f : f);
        merge(f.kind === "c" ? { ...part, nodes: part.nodes.slice(0, 14), edges: part.edges.slice(0, 26) } : part, n.id);
        restart(0.6);
      } catch {
        expanded.current.delete(n.id);
      }
    },
    [ds, merge, restart],
  );

  useEffect(() => {
    if (!expandRequest) return;
    const n = nodesRef.current.get(expandRequest.id);
    if (n) void expand(n);
  }, [expandRequest, expand]);

  // zoom and pan
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const z = d3zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.2, 4])
      .filter((e: Event) => !(e.target as Element).closest?.(".g-node") && (!("button" in e) || (e as MouseEvent).button === 0))
      .on("zoom", (e) => setTransform(e.transform));
    zoomRef.current = z;
    select(svg).call(z).on("dblclick.zoom", null);
    return () => {
      select(svg).on(".zoom", null);
    };
  }, []);
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg || !zoomRef.current || !size.w) return;
    select(svg).call(zoomRef.current.transform, zoomIdentity.translate(size.w / 2, size.h / 2).scale(compact ? 0.85 : 1));
  }, [size.w, size.h, compact, rootId, resetKey]);

  const fit = () => {
    const ns = [...nodesRef.current.values()].filter((n) => !hidden?.has(n.label));
    if (!ns.length || !svgRef.current || !zoomRef.current) return;
    const xs = ns.map((n) => n.x ?? 0);
    const ys = ns.map((n) => n.y ?? 0);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const k = Math.min(compact ? 1.1 : 1.6, 0.92 / Math.max((x1 - x0 + 80) / size.w, (y1 - y0 + 80) / size.h));
    select(svgRef.current)
      .transition()
      .duration(350)
      .call(zoomRef.current.transform, zoomIdentity.translate(size.w / 2 - ((x0 + x1) / 2) * k, size.h / 2 - ((y0 + y1) / 2) * k).scale(k));
  };
  fitRef.current = fit;
  const zoomBy = (k: number) => svgRef.current && zoomRef.current && select(svgRef.current).transition().duration(200).call(zoomRef.current.scaleBy, k);

  // node dragging
  const dragging = useRef<{ n: SNode; moved: boolean } | null>(null);
  const toGraph = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    return transform.invert([e.clientX - r.left, e.clientY - r.top]);
  };

  const nodes = [...nodesRef.current.values()].filter((n) => !hidden?.has(n.label));
  const visible = new Set(nodes.map((n) => n.id));
  const links = [...linksRef.current.values()].filter((l) => visible.has((l.source as SNode).id) && visible.has((l.target as SNode).id));
  const nb = useMemo(() => {
    if (!hover) return null;
    const s = new Set([hover]);
    for (const l of linksRef.current.values()) {
      const a = (l.source as SNode).id;
      const b = (l.target as SNode).id;
      if (a === hover) s.add(b);
      if (b === hover) s.add(a);
    }
    return s;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hover, nodes.length]);

  const showLabel = (n: SNode) =>
    n.id === rootId || n.id === hover || n.id === selectedId || nb?.has(n.id) ||
    (!compact && (n.label === "Buyer" || n.label === "PredictedTender" || n.label === "CPV" || (n.label === "Company" && n.ring <= 1))) ||
    (compact && (n.label === "Buyer" || n.label === "Company" || n.label === "Signal") && n.ring <= 1) ||
    transform.k > 1.8;

  const nodeTip = (n: SNode) => {
    const t = n.ti != null ? ds.tenders[n.ti] : null;
    return (
      <>
        <b>{n.name}</b>
        <br />
        {NODE_META[n.label].label}
        {t && ` · call ${pct(t.p12)} · ${t.dt}`}
        {n.label === "Notice" && ` · ${String(n.a.notice_kind ?? "")} ${String(n.a.date ?? "")}`}
        {n.label === "Company" && (n.a.eudamed_registered ? " · EUDAMED-registered" : "")}
        {focusOf(ds, n) && !expanded.current.has(n.id) && (
          <>
            <br />
            <i>Double-click to expand</i>
          </>
        )}
      </>
    );
  };

  void theme;
  return (
    <>
    <div className="graph-wrap" ref={wrap} style={compact ? { flex: 1, height: "auto" } : undefined}>
      <svg
        ref={svgRef}
        role="img"
        aria-label={`Knowledge graph around ${nodesRef.current.get(rootId)?.name ?? "the focus"}: ${nodes.length} nodes and ${links.length} links. A text list of the nodes is beside it.`}
        onClick={(e) => {
          if (!(e.target as Element).closest(".g-node")) onSelectNode?.(null);
        }}
      >
        <defs>
          <marker id="arrow" viewBox="0 -4 8 8" refX={8} refY={0} markerWidth={7} markerHeight={7} markerUnits="userSpaceOnUse" orient="auto">
            <path d="M0,-4L8,0L0,4" fill="var(--edge)" />
          </marker>
        </defs>
        <g transform={transform.toString()}>
          {links.map((l) => {
            const s = l.source as SNode;
            const t = l.target as SNode;
            const hot = hover && (s.id === hover || t.id === hover);
            const dim = hover && !hot;
            const dx = (t.x ?? 0) - (s.x ?? 0);
            const dy = (t.y ?? 0) - (s.y ?? 0);
            const d = Math.hypot(dx, dy) || 1;
            const rt = NODE_META[t.label].r + 3;
            return (
              <line
                key={l.key}
                className={`g-edge${hot ? " hot" : ""}${dim ? " dim" : ""}`}
                x1={s.x}
                y1={s.y}
                x2={(t.x ?? 0) - (dx / d) * rt}
                y2={(t.y ?? 0) - (dy / d) * rt}
                strokeWidth={l.type === "INCUMBENT_OF" ? 2.2 : l.type === "BOUGHT_FROM" ? Math.min(4, 0.8 + Number(l.a?.wins ?? 1) / 6) : 1.2}
                strokeDasharray={PREDICTED.has(l.type) ? "4 3" : undefined}
                markerEnd={compact ? undefined : "url(#arrow)"}
                onPointerMove={(e) =>
                  tip.show(e, (
                    <>
                      {trunc(s.name, 40)} <b>{EDGE_LABEL[l.type] ?? l.type}</b> {trunc(t.name, 40)}
                      {l.a && (
                        <div style={{ opacity: 0.8 }}>
                          {Object.entries(l.a)
                            .filter(([k]) => k !== "rank")
                            .map(([k, v]) => `${k.replace(/_/g, " ")}: ${typeof v === "number" && v <= 1 && k !== "wins" ? pct(v, 1) : String(v)}`)
                            .join(" · ")}
                        </div>
                      )}
                    </>
                  ))
                }
                onPointerLeave={tip.hide}
                style={{ pointerEvents: "stroke" }}
              />
            );
          })}
          {nodes.map((n) => {
            const m = NODE_META[n.label];
            const r = n.id === rootId ? m.r * 1.6 : n.label === "PredictedTender" && n.ti != null ? m.r * (0.7 + (ds.tenders[n.ti].p12 ?? 0.3) * 0.6) : m.r;
            const dim = nb && !nb.has(n.id);
            const expandable = !!focusOf(ds, n) && !expanded.current.has(n.id);
            return (
              <g
                key={n.id}
                className={`g-node${dim ? " dim" : ""}${n.id === selectedId ? " sel" : ""}${n.id === rootId ? " focus" : ""}`}
                transform={`translate(${n.x ?? 0},${n.y ?? 0})`}
                tabIndex={compact ? -1 : 0}
                role="button"
                aria-label={`${m.label}: ${n.name}${expandable ? ". Press Enter to expand." : ""}`}
                onPointerEnter={(e) => {
                  setHover(n.id);
                  tip.show(e, nodeTip(n));
                }}
                onPointerMove={(e) => tip.show(e, nodeTip(n))}
                onPointerLeave={() => {
                  setHover(null);
                  tip.hide();
                }}
                onPointerDown={(e) => {
                  (e.currentTarget as Element).setPointerCapture(e.pointerId);
                  dragging.current = { n, moved: false };
                }}
                onPointerUp={() => {
                  const d = dragging.current;
                  dragging.current = null;
                  if (d && d.moved) {
                    simRef.current?.alphaTarget(0);
                    if (n.id !== rootId) {
                      n.fx = null;
                      n.fy = null;
                    }
                  }
                }}
                onPointerMoveCapture={(e) => {
                  const d = dragging.current;
                  if (!d || d.n !== n || !(e.buttons & 1)) return;
                  const [x, y] = toGraph(e);
                  if (!d.moved) simRef.current?.alphaTarget(0.25).restart();
                  d.moved = true;
                  n.fx = x;
                  n.fy = y;
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  if (compact && n.ti != null && n.id !== rootId) selectTender(n.ti);
                  onSelectNode?.(n);
                }}
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  void expand(n);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void expand(n);
                  if (e.key === " ") {
                    e.preventDefault();
                    onSelectNode?.(n);
                  }
                }}
              >
                {m.shape === "circle" ? <circle r={r} fill={m.color} /> : <path d={shapePath(m.shape, r)} fill={m.color} />}
                {expandable && !compact && <circle r={r + 3.5} fill="none" stroke={m.color} strokeOpacity={0.45} strokeDasharray="2 2" />}
                {showLabel(n) && (
                  <text x={r + 4} y={3.5}>
                    {trunc(n.label === "PredictedTender" && n.id !== rootId ? n.name.split(": ").slice(1).join(": ") || n.name : n.name, n.id === rootId ? 60 : 28)}
                  </text>
                )}
              </g>
            );
          })}
        </g>
      </svg>
      {(loading || err) && (
        <div className="loading" role="status">
          {err ? <span role="alert">Could not load the graph: {err}</span> : <div className="spinner" />}
        </div>
      )}
      <div className="graph-overlay" style={{ right: 10, top: 10, flexDirection: compact ? "row" : "column" }}>
        <button className="icon-btn" aria-label="Zoom in" onClick={() => zoomBy(1.3)}>
          <Plus size={15} />
        </button>
        <button className="icon-btn" aria-label="Zoom out" onClick={() => zoomBy(1 / 1.3)}>
          <Minus size={15} />
        </button>
        <button className="icon-btn" aria-label="Fit graph to view" onClick={fit}>
          <ArrowsOut size={15} />
        </button>
        {!compact && (
          <button
            className="icon-btn"
            aria-label="Shake the layout"
            onClick={() => {
              for (const n of nodesRef.current.values()) if (n.id !== rootId) (n.fx = null), (n.fy = null);
              simRef.current?.alpha(0.8).restart();
            }}
          >
            <ArrowCounterClockwise size={15} />
          </button>
        )}
      </div>
      {tip.node}
    </div>
    {compact && <CompactLegend nodes={nodes} />}
    </>
  );
}

function CompactLegend({ nodes }: { nodes: SNode[] }) {
  const present = NODE_ORDER.filter((l) => nodes.some((n) => n.label === l));
  return (
    <div className="graph-legend compact" aria-hidden>
      {present.map((l) => (
        <span key={l} className="legend-btn" style={{ cursor: "default" }}>
          <svg width={12} height={12} viewBox="-7 -7 14 14">
            {NODE_META[l].shape === "circle" ? <circle r={5} fill={NODE_META[l].color} /> : <path d={shapePath(NODE_META[l].shape, 4.5)} fill={NODE_META[l].color} />}
          </svg>
          {NODE_META[l].label}
        </span>
      ))}
    </div>
  );
}

export { shapePath };
