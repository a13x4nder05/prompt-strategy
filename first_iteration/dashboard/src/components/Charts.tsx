import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import type { Lens, Tender } from "../data";
import { LENSES } from "../data";
import { addMonths, LENS_META, monthLabel, openness, pct } from "../model";
import { useStore } from "../store";
import { useTooltip } from "./ui";
import { countryName } from "./FilterRail";

export function useSize<T extends HTMLElement>(): [RefObject<T | null>, { w: number; h: number }] {
  const ref = useRef<T>(null);
  const [s, setS] = useState({ w: 0, h: 0 });
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setS({ w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, s];
}

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
const LENS_VAR: Record<Lens, string> = { open_renewal: "--lens-open", new_field: "--lens-field", new_buyer: "--lens-buyer", watch: "--lens-watch" };

function LensLegend() {
  return (
    <div className="legend" aria-hidden>
      {LENSES.map((l) => (
        <span key={l}>
          <i className="sw" style={{ background: LENS_META[l].color }} />
          {LENS_META[l].label}
        </span>
      ))}
    </div>
  );
}

const jitter = (i: number) => (((i * 2654435761) % 1000) / 1000 - 0.5) * 0.03;

// ---------------------------------------------------------------------------------------------
// Opportunity map: chance of a call (x) against how open the field is (y). Drag to brush.
// ---------------------------------------------------------------------------------------------
export function ScatterMap({ all }: { all: Tender[] }) {
  const { filters, patch, select, selected, theme, ds } = useStore();
  const [wrap, { w }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const h = 178;
  const m = { l: 44, r: 10, t: 8, b: 26 };
  const iw = Math.max(10, w - m.l - m.r);
  const ih = h - m.t - m.b;
  const X = (x: number) => m.l + x * iw;
  const Y = (y: number) => m.t + (1 - y) * ih;
  const pts = useMemo(
    () => all.map((t) => ({ t, x: Math.max(0, Math.min(1, (t.p12 ?? 0) + jitter(t.i) * 0.3)), y: Math.max(0, Math.min(1, openness(t) + jitter(t.i + 7))) })),
    [all],
  );
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const tip = useTooltip();
  const b = filters.brush;

  useEffect(() => {
    const c = canvas.current;
    if (!c || !w) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr;
    c.height = h * dpr;
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const col = Object.fromEntries(LENSES.map((l) => [l, cssVar(LENS_VAR[l])])) as Record<Lens, string>;
    // grid
    g.strokeStyle = cssVar("--grid");
    g.lineWidth = 1;
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      g.beginPath();
      g.moveTo(X(v), m.t);
      g.lineTo(X(v), m.t + ih);
      g.moveTo(m.l, Y(v));
      g.lineTo(m.l + iw, Y(v));
      g.stroke();
    }
    // sweet-spot quadrant
    g.fillStyle = cssVar("--accent-soft");
    g.globalAlpha = 0.55;
    g.fillRect(X(0.7), Y(1), X(1) - X(0.7), Y(0.6) - Y(1));
    g.globalAlpha = 1;
    // draw watch first so deal types sit on top
    const order = [...pts].sort((a, z) => (a.t.lens[0] === "watch" ? 0 : 1) - (z.t.lens[0] === "watch" ? 0 : 1));
    for (const p of order) {
      const tx = p.t.p12 ?? 0;
      const ty = openness(p.t);
      const inside = !b || (tx >= b.x0 && tx <= b.x1 && ty >= b.y0 && ty <= b.y1);
      g.globalAlpha = inside ? (p.t.lens[0] === "watch" ? 0.35 : 0.7) : 0.08;
      g.fillStyle = col[p.t.lens[0]];
      g.beginPath();
      g.arc(X(p.x), Y(p.y), p.t.lens[0] === "watch" ? 1.8 : 2.4, 0, Math.PI * 2);
      g.fill();
    }
    g.globalAlpha = 1;
    if (selected != null) {
      const p = pts.find((q) => q.t.i === selected);
      if (p) {
        g.strokeStyle = cssVar("--accent");
        g.lineWidth = 2.5;
        g.beginPath();
        g.arc(X(p.x), Y(p.y), 7, 0, Math.PI * 2);
        g.stroke();
      }
    }
  }, [pts, w, b, selected, theme]);

  const toData = (e: React.PointerEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    return { x: Math.max(0, Math.min(1, (e.clientX - r.left - m.l) / iw)), y: Math.max(0, Math.min(1, 1 - (e.clientY - r.top - m.t) / ih)), px: e.clientX - r.left, py: e.clientY - r.top };
  };
  const nearest = (px: number, py: number) => {
    let best: (typeof pts)[number] | null = null;
    let bd = 100;
    for (const p of pts) {
      const d = (X(p.x) - px) ** 2 + (Y(p.y) - py) ** 2;
      if (d < bd) {
        bd = d;
        best = p;
      }
    }
    return best;
  };
  const rect = drag ?? (b ? { x0: b.x0, x1: b.x1, y0: b.y0, y1: b.y1 } : null);
  const nr = rect && { x: X(Math.min(rect.x0, rect.x1)), y: Y(Math.max(rect.y0, rect.y1)), w: Math.abs(X(rect.x1) - X(rect.x0)), h: Math.abs(Y(rect.y1) - Y(rect.y0)) };

  return (
    <section className="panel" aria-labelledby="scatter-h">
      <div className="panel-head">
        <h2 id="scatter-h">Likely and open: where to aim</h2>
        <div className="right">
          <button className="link-btn" onClick={() => patch({ brush: { x0: 0.7, x1: 1, y0: 0.6, y1: 1 } })} title="Select calls that are likely (≥70%) with an open field (≥60%)">
            Sweet spot
          </button>
          {b && (
            <button className="link-btn" onClick={() => patch({ brush: null })}>
              Clear selection
            </button>
          )}
        </div>
      </div>
      <div className="panel-body" ref={wrap} style={{ height: h + 30, flex: "none" }}>
        <canvas ref={canvas} style={{ width: w, height: h, position: "absolute", left: 8, top: 4 }} aria-hidden />
        <svg
          className="chart-svg"
          width={w}
          height={h}
          style={{ position: "absolute", left: 8, top: 4, cursor: "crosshair", touchAction: "none" }}
          role="img"
          aria-label={`Scatter of ${all.length} calls: chance of a call against field openness. Drag to select an area; click a dot to open it.`}
          onPointerDown={(e) => {
            (e.currentTarget as SVGElement).setPointerCapture(e.pointerId);
            const d = toData(e);
            setDrag({ x0: d.x, y0: d.y, x1: d.x, y1: d.y });
          }}
          onPointerMove={(e) => {
            const d = toData(e);
            if (drag) setDrag({ ...drag, x1: d.x, y1: d.y });
            else {
              const p = nearest(d.px, d.py);
              if (p)
                tip.show(e, (
                  <>
                    <b>{p.t.bn}</b>
                    <br />
                    {p.t.c} · {p.t.g} {ds.groupLabel.get(p.t.g)}
                    <br />
                    {LENS_META[p.t.lens[0]].label} · call {pct(p.t.p12)} · {p.t.keep != null ? `incumbent keeps ${pct(p.t.keep)}` : "no incumbent"}
                  </>
                ));
              else tip.hide();
            }
          }}
          onPointerLeave={tip.hide}
          onPointerUp={(e) => {
            if (!drag) return;
            const d = toData(e);
            const small = Math.abs(X(drag.x0) - X(d.x)) < 5 && Math.abs(Y(drag.y0) - Y(d.y)) < 5;
            if (small) {
              const p = nearest(d.px, d.py);
              if (p) select(p.t.i);
            } else {
              patch({ brush: { x0: Math.min(drag.x0, d.x), x1: Math.max(drag.x0, d.x), y0: Math.min(drag.y0, d.y), y1: Math.max(drag.y0, d.y) } });
            }
            setDrag(null);
          }}
          onDoubleClick={() => patch({ brush: null })}
        >
          {[0, 0.5, 1].map((v) => (
            <text key={`x${v}`} x={X(v)} y={h - 12} textAnchor={v === 0 ? "start" : v === 1 ? "end" : "middle"}>
              {Math.round(v * 100)}%
            </text>
          ))}
          {[0, 0.5, 1].map((v) => (
            <text key={`y${v}`} x={m.l - 5} y={Y(v) + 3} textAnchor="end">
              {Math.round(v * 100)}%
            </text>
          ))}
          <text x={m.l + iw} y={h - 1} textAnchor="end">
            Chance the call is published →
          </text>
          <text transform={`translate(10,${m.t + ih / 2}) rotate(-90)`} textAnchor="middle">
            Chance a newcomer can win →
          </text>
          <text x={X(0.985)} y={Y(0.97) + 6} textAnchor="end" style={{ fill: "var(--accent)", fontWeight: 600 }}>
            Sweet spot
          </text>
          {nr && <rect x={nr.x} y={nr.y} width={nr.w} height={nr.h} fill="var(--primary)" fillOpacity={0.08} stroke="var(--primary)" strokeDasharray="4 3" />}
        </svg>
        <div style={{ position: "absolute", left: 12, bottom: 0, right: 8 }}>
          <LensLegend />
        </div>
      </div>
      {tip.node}
    </section>
  );
}

// ---------------------------------------------------------------------------------------------
// Timeline: calls whose expected window covers each month, stacked by deal type
// ---------------------------------------------------------------------------------------------
const START = "2026-12";
const MONTHS = Array.from({ length: 13 }, (_, k) => addMonths(START, k));

export function Timeline({ all }: { all: Tender[] }) {
  const { filters, patch } = useStore();
  const [wrap, { w }] = useSize<HTMLDivElement>();
  const tip = useTooltip();
  const h = 178;
  const m = { l: 30, r: 6, t: 8, b: 26 };
  const data = useMemo(() => {
    const rows = MONTHS.map((mo) => ({ mo, by: { open_renewal: 0, new_field: 0, new_buyer: 0, watch: 0 } as Record<Lens, number>, n: 0 }));
    let none = 0;
    for (const t of all) {
      if (!t.w0 || !t.w1) {
        none++;
        continue;
      }
      for (const r of rows) {
        if (r.mo >= t.w0 && r.mo <= t.w1) {
          r.by[t.lens[0]]++;
          r.n++;
        }
      }
    }
    return { rows, none, max: Math.max(1, ...rows.map((r) => r.n)) };
  }, [all]);
  const iw = Math.max(10, w - m.l - m.r);
  const ih = h - m.t - m.b;
  const bw = iw / MONTHS.length;
  const sel = filters.months;
  const anchor = useRef<string | null>(null);

  return (
    <section className="panel" aria-labelledby="tl-h">
      <div className="panel-head">
        <h2 id="tl-h">When calls are expected (2027)</h2>
        <div className="right">
          {sel && (
            <button className="link-btn" onClick={() => patch({ months: null })}>
              Clear months
            </button>
          )}
        </div>
      </div>
      <div className="panel-body" ref={wrap} style={{ height: h + 30, flex: "none" }}>
        <svg className="chart-svg" width={w} height={h} role="img" aria-label="Calls whose expected publication window covers each month of 2027, by deal type">
          {[0.5, 1].map((v) => (
            <g key={v}>
              <line className="gridline" x1={m.l} x2={m.l + iw} y1={m.t + ih * (1 - v)} y2={m.t + ih * (1 - v)} />
              <text x={m.l - 4} y={m.t + ih * (1 - v) + 3} textAnchor="end">
                {Math.round(data.max * v).toLocaleString("en")}
              </text>
            </g>
          ))}
          {data.rows.map((r, k) => {
            const on = sel && r.mo >= sel[0] && r.mo <= sel[1];
            let y = m.t + ih;
            return (
              <g
                key={r.mo}
                role="button"
                tabIndex={0}
                aria-label={`${monthLabel(r.mo)}: ${r.n} calls. ${on ? "Selected." : "Select."}`}
                aria-pressed={!!on}
                style={{ cursor: "pointer", outline: "none" }}
                onClick={(e) => {
                  if (e.shiftKey && anchor.current) {
                    const a = anchor.current < r.mo ? anchor.current : r.mo;
                    const z = anchor.current < r.mo ? r.mo : anchor.current;
                    patch({ months: [a, z] });
                  } else if (sel && sel[0] === r.mo && sel[1] === r.mo) {
                    patch({ months: null });
                    anchor.current = null;
                  } else {
                    patch({ months: [r.mo, r.mo] });
                    anchor.current = r.mo;
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    patch({ months: sel && sel[0] === r.mo && sel[1] === r.mo ? null : [r.mo, r.mo] });
                  }
                }}
                onPointerMove={(e) =>
                  tip.show(e, (
                    <>
                      <b>{monthLabel(r.mo)}</b> · {r.n.toLocaleString("en")} calls could publish
                      {LENSES.map((l) => (
                        <div key={l}>
                          {LENS_META[l].label}: {r.by[l]}
                        </div>
                      ))}
                    </>
                  ))
                }
                onPointerLeave={tip.hide}
              >
                <rect x={m.l + k * bw} y={m.t} width={bw} height={ih} fill={on ? "var(--primary-soft)" : "transparent"} />
                {LENSES.map((l) => {
                  const hh = (r.by[l] / data.max) * ih;
                  y -= hh;
                  return <rect key={l} x={m.l + k * bw + bw * 0.15} y={y} width={bw * 0.7} height={Math.max(0, hh)} fill={LENS_META[l].color} opacity={sel && !on ? 0.35 : l === "watch" ? 0.55 : 0.9} rx={1.5} />;
                })}
                <text x={m.l + k * bw + bw / 2} y={h - 12} textAnchor="middle" style={{ fontWeight: r.mo.endsWith("-01") ? 600 : 400 }}>
                  {r.mo.endsWith("-01") || (k === 0 && bw > 44) ? monthLabel(r.mo) : monthLabel(r.mo, false).slice(0, bw > 30 ? 3 : 1)}
                </text>
              </g>
            );
          })}
        </svg>
        <div className="helper chart-note" style={{ position: "absolute", left: 12, right: 8, bottom: 2 }} title="New buyers and new categories have no window: any time in 2027.">
          Click a month, shift-click to extend · {data.none.toLocaleString("en")} calls have no window
        </div>
      </div>
      {tip.node}
    </section>
  );
}

// ---------------------------------------------------------------------------------------------
// Countries, stacked by deal type; click to filter
// ---------------------------------------------------------------------------------------------
export function CountryBars({ all }: { all: Tender[] }) {
  const { filters, patch } = useStore();
  const tip = useTooltip();
  const data = useMemo(() => {
    const m = new Map<string, Record<Lens, number> & { n: number }>();
    for (const t of all) {
      const r = m.get(t.c) ?? { open_renewal: 0, new_field: 0, new_buyer: 0, watch: 0, n: 0 };
      r[t.lens[0]]++;
      r.n++;
      m.set(t.c, r);
    }
    return [...m.entries()].sort((a, b) => b[1].n - a[1].n).slice(0, 9);
  }, [all]);
  const max = Math.max(1, ...data.map(([, r]) => r.n));
  return (
    <section className="panel" aria-labelledby="cb-h">
      <div className="panel-head">
        <h2 id="cb-h">Calls by country</h2>
        <div className="right">
          {filters.countries.length > 0 && (
            <button className="link-btn" onClick={() => patch({ countries: [] })}>
              Clear
            </button>
          )}
        </div>
      </div>
      <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 3, paddingTop: 6 }}>
        {data.map(([c, r]) => {
          const on = filters.countries.includes(c);
          return (
            <button
              key={c}
              onClick={() => patch({ countries: on ? filters.countries.filter((x) => x !== c) : [...filters.countries, c] })}
              aria-pressed={on}
              aria-label={`${countryName(c)}: ${r.n} calls`}
              onPointerMove={(e) =>
                tip.show(e, (
                  <>
                    <b>{countryName(c)}</b> · {r.n} calls
                    {LENSES.map((l) => (
                      <div key={l}>
                        {LENS_META[l].label}: {r[l]}
                      </div>
                    ))}
                  </>
                ))
              }
              onPointerLeave={tip.hide}
              style={{ display: "grid", gridTemplateColumns: "26px 1fr 40px", alignItems: "center", gap: 6, border: 0, padding: "1px 4px", borderRadius: 5, background: on ? "var(--primary-soft)" : "transparent", minHeight: 18 }}
            >
              <span className="mono" style={{ fontSize: 13, textAlign: "left", fontWeight: on ? 600 : 400 }}>
                {c}
              </span>
              <span style={{ display: "flex", height: 10, borderRadius: 3, overflow: "hidden", width: `${(r.n / max) * 100}%` }}>
                {LENSES.map((l) => (
                  <span key={l} style={{ width: `${(r[l] / r.n) * 100}%`, background: LENS_META[l].color, opacity: l === "watch" ? 0.55 : 0.9 }} />
                ))}
              </span>
              <span className="num" style={{ fontSize: 13, textAlign: "right", color: "var(--muted)" }}>
                {r.n.toLocaleString("en")}
              </span>
            </button>
          );
        })}
      </div>
      {tip.node}
    </section>
  );
}

