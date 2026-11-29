import { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ArrowSquareOut, Buildings, CaretDown, CaretUp, Factory, FileText, Flag, Graph, Info, Lightning, Target } from "@phosphor-icons/react";
import { LENS_META } from "../model";
import { LENSES } from "../data";
import type { Focus } from "../store";
import type { FCard, FModel, FRow } from "../flowModel";

const KIND_ICON = { tender: Target, buyer: Buildings, company: Factory, signal: Lightning, notice: FileText, context: Info, list: Factory, country: Flag };
const KIND_LABEL = { tender: "Predicted call", buyer: "Buyer", company: "Company", signal: "Signal", notice: "Notice", context: "Context", list: "", country: "Country" };

interface Path {
  key: string;
  d: string;
  kind: "fact" | "predicted";
  cards: [string, string];
}

/** Columns of cards with curved links between them (cards and their rows are the link anchors). */
export default function FlowGraph({ model, onFocus }: { model: FModel; onFocus: (f: Focus) => void }) {
  const inner = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const [hover, setHover] = useState<string | null>(null);
  const [paths, setPaths] = useState<Path[]>([]);
  const [size, setSize] = useState({ w: 0, h: 0 });

  // which card each anchor (card or row id) belongs to
  const cardOf = useMemo(() => {
    const m = new Map<string, string>();
    for (const col of model.columns)
      for (const c of col.cards) {
        m.set(c.id, c.id);
        for (const r of c.rows ?? []) m.set(r.id, c.id);
      }
    return m;
  }, [model]);
  const isOpen = useCallback((c: FCard) => open[c.id] ?? c.open ?? false, [open]);

  const measure = useCallback(() => {
    const el = inner.current;
    if (!el) return;
    const base = el.getBoundingClientRect();
    const anchors = new Map<string, HTMLElement>();
    el.querySelectorAll<HTMLElement>("[data-anchor]").forEach((a) => anchors.set(a.dataset.anchor!, a));
    const out: Path[] = [];
    for (const l of model.links) {
      const fc = cardOf.get(l.from);
      const tc = cardOf.get(l.to);
      if (!fc || !tc) continue;
      const fa = anchors.get(l.from) ?? anchors.get(fc);
      const ta = anchors.get(l.to) ?? anchors.get(tc);
      const fCard = anchors.get(fc);
      const tCard = anchors.get(tc);
      if (!fa || !ta || !fCard || !tCard) continue;
      const fr = fCard.getBoundingClientRect();
      const tr = tCard.getBoundingClientRect();
      const fy = fa.getBoundingClientRect();
      const ty = ta.getBoundingClientRect();
      let x1 = fr.right - base.left;
      let y1 = fy.top + Math.min(fy.height, 44) / 2 - base.top;
      let x2 = tr.left - base.left;
      let y2 = ty.top + Math.min(ty.height, 44) / 2 - base.top;
      if (x1 > x2) {
        // drawn right to left: start from the left card's right edge
        x1 = tr.right - base.left;
        x2 = fr.left - base.left;
        [y1, y2] = [y2, y1];
      }
      const dx = Math.max(28, (x2 - x1) * 0.5);
      out.push({ key: `${l.from}>${l.to}`, d: `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2 - 7},${y2}`, kind: l.kind, cards: [fc, tc] });
    }
    setPaths(out);
    setSize({ w: el.scrollWidth, h: el.scrollHeight });
  }, [model, cardOf]);

  useLayoutEffect(() => {
    measure();
    const el = inner.current;
    if (!el) return;
    const ro = new ResizeObserver(() => measure());
    ro.observe(el);
    el.querySelectorAll(".flow-col").forEach((c) => ro.observe(c));
    return () => ro.disconnect();
  }, [measure, open]);

  const hot = (p: Path) => hover != null && (p.cards[0] === hover || p.cards[1] === hover);
  const linked = useMemo(() => {
    if (!hover) return null;
    const s = new Set([hover]);
    for (const p of paths) if (p.cards.includes(hover)) p.cards.forEach((c) => s.add(c));
    return s;
  }, [hover, paths]);

  return (
    <div className="flow-scroll">
      <div className="flow" ref={inner} style={{ gridTemplateColumns: model.columns.map((c) => (c.wide ? "minmax(300px, 1.3fr)" : "minmax(230px, 1fr)")).join(" ") }}>
        <svg className="flow-links" width={size.w} height={size.h} aria-hidden>
          <defs>
            <marker id="flow-arrow" viewBox="0 0 8 8" refX="1" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="var(--edge)" />
            </marker>
            <marker id="flow-arrow-hot" viewBox="0 0 8 8" refX="1" refY="4" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="var(--primary-hover)" />
            </marker>
          </defs>
          {paths.map((p) => {
            const h = hot(p);
            return (
              <path
                key={p.key}
                d={p.d}
                className={`flow-link ${p.kind}${h ? " hot" : ""}${hover && !h ? " dim" : ""}`}
                markerEnd={`url(#${h ? "flow-arrow-hot" : "flow-arrow"})`}
              />
            );
          })}
        </svg>
        {model.columns.map((col, k) => (
          <section className="flow-col" key={col.title} aria-label={col.title}>
            <header className="flow-col-head">
              <span className="flow-pill">{col.title}</span>
              <span className="flow-hint">{col.hint}</span>
            </header>
            {col.cards.length === 0 && <p className="flow-empty">Nothing in this column for this {model.kind === "t" ? "call" : model.kind === "b" ? "buyer" : "company"}.</p>}
            {col.cards.map((c) => (
              <Card
                key={c.id}
                c={c}
                open={isOpen(c)}
                dim={!!linked && !linked.has(c.id)}
                toggle={() => setOpen((o) => ({ ...o, [c.id]: !isOpen(c) }))}
                onHover={setHover}
                onFocus={onFocus}
                firstCol={k === 0}
              />
            ))}
          </section>
        ))}
      </div>
    </div>
  );
}

function Card({ c, open, dim, toggle, onHover, onFocus }: { c: FCard; open: boolean; dim: boolean; toggle: () => void; onHover: (id: string | null) => void; onFocus: (f: Focus) => void; firstCol: boolean }) {
  const Icon = KIND_ICON[c.kind];
  const hasRows = !!c.rows?.length;
  const titleEl = c.onClick ? (
    <button className="flow-title link" onClick={c.onClick} aria-pressed={!!c.selected}>
      {c.title}
    </button>
  ) : c.focus ? (
    <button className="flow-title link" onClick={() => onFocus(c.focus!)} title={`Put ${c.title} at the centre`}>
      {c.title}
    </button>
  ) : c.href ? (
    <a className="flow-title link" href={c.href} target="_blank" rel="noreferrer">
      {c.title} <ArrowSquareOut size={12} aria-hidden />
    </a>
  ) : (
    <span className="flow-title">{c.title}</span>
  );
  return (
    <article
      className={`flow-card k-${c.kind}${c.main ? " main" : ""}${dim ? " dim" : ""}${c.selected ? " selected" : ""}${c.onClick ? " clickable" : ""}`}
      onClick={(e) => {
        if (c.onClick && !(e.target as HTMLElement).closest("button, a")) c.onClick();
      }}
      data-anchor={c.id}
      onMouseEnter={() => onHover(c.id)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(c.id)}
      onBlur={() => onHover(null)}
    >
      <div className="flow-card-head">
        {c.kind !== "list" && (
          <span className="flow-kind" title={KIND_LABEL[c.kind]}>
            <Icon size={15} weight="bold" aria-hidden />
            <span className="sr-only">{KIND_LABEL[c.kind]}: </span>
          </span>
        )}
        <div className="flow-head-text">
          {titleEl}
          {c.subtitle && <div className="flow-sub">{c.subtitle}</div>}
        </div>
        {c.onClick && c.focus && (
          <button className="flow-chev" aria-label={`Open the graph of ${c.title}`} title="Open its graph" onClick={() => onFocus(c.focus!)}>
            <Graph size={15} weight="bold" />
          </button>
        )}
        {(c.count != null || hasRows) && (
          <span className="flow-count num">{c.count ?? c.rows?.length}</span>
        )}
        {hasRows && (
          <button className="flow-chev" aria-expanded={open} aria-label={open ? `Collapse ${c.title}` : `Expand ${c.title}`} onClick={toggle}>
            {open ? <CaretUp size={14} weight="bold" /> : <CaretDown size={14} weight="bold" />}
          </button>
        )}
      </div>
      {c.bar && (
        <div className="flow-bar" aria-label={LENSES.filter((l) => c.bar![l]).map((l) => `${c.bar![l]} ${LENS_META[l].label}`).join(", ")}>
          {LENSES.filter((l) => c.bar![l]).map((l) => (
            <span key={l} style={{ flex: c.bar![l], background: LENS_META[l].color }} title={`${c.bar![l]} ${LENS_META[l].label}`} />
          ))}
        </div>
      )}
      {c.badges && c.badges.length > 0 && (
        <div className="flow-badges">
          {c.badges.map((b) => (
            <span key={b.text} className={`tone tone-${b.tone}`}>
              {b.text}
            </span>
          ))}
        </div>
      )}
      {hasRows && open && (
        <ul className="flow-rows">
          {c.rows!.map((r) => (
            <Row key={r.id} r={r} onFocus={onFocus} />
          ))}
          {c.more && <li className="flow-more">{c.more}</li>}
        </ul>
      )}
    </article>
  );
}

function Row({ r, onFocus }: { r: FRow; onFocus: (f: Focus) => void }) {
  const label = r.focus ? (
    <button className="flow-row-label link" onClick={() => onFocus(r.focus!)} title={r.title ?? `Put ${r.label} at the centre`}>
      {r.label}
    </button>
  ) : r.href ? (
    <a className="flow-row-label link" href={r.href} target="_blank" rel="noreferrer" title={r.title}>
      {r.label}
    </a>
  ) : (
    <span className="flow-row-label" title={r.title}>
      {r.label}
    </span>
  );
  return (
    <li className="flow-row" data-anchor={r.id}>
      {label}
      {r.badge && <span className={`tone tone-${r.badge.tone}`}>{r.badge.text}</span>}
      {r.value && <span className="flow-row-value num">{r.value}</span>}
    </li>
  );
}
