import { useEffect, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { CaretDown, CaretUp, DownloadSimple, Sliders, Link as LinkIcon } from "@phosphor-icons/react";
import type { Tender } from "../data";
import { DEFAULT_WEIGHTS, eur, toCSV, download, windowLabel, type Weights } from "../model";
import { useStore } from "../store";
import { Conf, EarlyWarning, LensBadge, Meter, StarButton } from "./ui";

export type SortKey = "priority" | "p12" | "keep" | "v" | "window" | "bn" | "c" | "conf" | "inc";

const COLS: { k: SortKey | null; label: string; title?: string; numeric?: boolean }[] = [
  { k: null, label: "" },
  { k: "bn", label: "Buyer and CPV group" },
  { k: "c", label: "Ctry" },
  { k: null, label: "Deal type" },
  { k: "window", label: "Window" },
  { k: "p12", label: "Call in 12 m", title: "Chance the buyer calls in this group within 12 months", numeric: true },
  { k: "keep", label: "Inc. keeps", title: "Chance the incumbent keeps the contract (lower = more open)", numeric: true },
  { k: "v", label: "Est. value", title: "Median estimated value from the call brief", numeric: true },
  { k: "inc", label: "Incumbent" },
  { k: "conf", label: "Brief" },
  { k: "priority", label: "Priority", title: "Your weighted score (see Ranking weights)", numeric: true },
];

export default function TenderTable({
  rows,
  sort,
  setSort,
  pr,
}: {
  rows: Tender[];
  sort: { key: SortKey; dir: 1 | -1 };
  setSort: (s: { key: SortKey; dir: 1 | -1 }) => void;
  pr: Float64Array;
}) {
  const { ds, selected, select, shortlist, toggleShort, weights, toast, openGraph } = useStore();
  const parent = useRef<HTMLDivElement>(null);
  const [weightsOpen, setWeightsOpen] = useState(false);
  const v = useVirtualizer({ count: rows.length, getScrollElement: () => parent.current, estimateSize: () => 44, overscan: 12 });

  // keyboard: j/k, arrows, s (shortlist), g (graph), Esc
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
      const pos = selected == null ? -1 : rows.findIndex((t) => t.i === selected);
      if (e.key === "j" || (e.key === "ArrowDown" && (e.target as HTMLElement).closest?.(".grid-table"))) {
        e.preventDefault();
        const n = rows[Math.min(rows.length - 1, pos + 1)];
        if (n) {
          select(n.i);
          v.scrollToIndex(Math.min(rows.length - 1, pos + 1), { align: "auto" });
        }
      } else if (e.key === "k" || (e.key === "ArrowUp" && (e.target as HTMLElement).closest?.(".grid-table"))) {
        e.preventDefault();
        const n = rows[Math.max(0, pos - 1)];
        if (n) {
          select(n.i);
          v.scrollToIndex(Math.max(0, pos - 1), { align: "auto" });
        }
      } else if (e.key === "Escape" && selected != null) select(null);
      else if (e.key === "s" && selected != null) {
        const t = ds.tenders[selected];
        toggleShort(t.id);
        toast(shortlist.has(t.id) ? "Removed from shortlist" : "Added to shortlist");
      } else if (e.key === "g" && selected != null) openGraph({ kind: "t", i: selected });
    };
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, [rows, selected, select, v, ds, toggleShort, toast, shortlist, openGraph]);

  const exportCSV = () => {
    download(`tender-foresight-2027-${rows.length}-calls.csv`, toCSV(rows, ds.groupLabel, weights));
    toast(`Exported ${rows.length.toLocaleString("en")} calls as CSV`);
  };
  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(location.href);
      toast("Link to this view copied");
    } catch {
      toast("Copy failed: the address bar holds the link to this view");
    }
  };

  return (
    <section className="panel table-panel" aria-label="Predicted calls">
      <div className="table-toolbar">
        <span className="count num">{rows.length.toLocaleString("en")}</span>
        <span className="muted">calls · sorted by {COLS.find((c) => c.k === sort.key)?.label.toLowerCase()}</span>
        <div style={{ marginLeft: "auto", display: "flex", gap: 6, position: "relative", flexWrap: "wrap" }}>
          <button className="btn" aria-expanded={weightsOpen} onClick={() => setWeightsOpen((o) => !o)}>
            <Sliders size={14} aria-hidden /> Ranking weights
          </button>
          <button className="btn" onClick={copyLink}>
            <LinkIcon size={14} aria-hidden /> Copy link
          </button>
          <button className="btn" onClick={exportCSV} disabled={!rows.length}>
            <DownloadSimple size={14} aria-hidden /> Export CSV
          </button>
          {weightsOpen && <WeightsPopover onClose={() => setWeightsOpen(false)} />}
        </div>
      </div>
      <div className="grid-table" ref={parent} tabIndex={0} aria-label="Calls table; use j and k or the arrow keys to move">
        <div className="trow thead" role="row">
          {COLS.map((c, k) => (
            <div key={k} role="columnheader" aria-sort={c.k && sort.key === c.k ? (sort.dir === 1 ? "ascending" : "descending") : undefined} title={c.title} style={{ textAlign: c.numeric ? "right" : "left" }}>
              {c.k ? (
                <button
                  className="th-btn"
                  data-active={sort.key === c.k}
                  onClick={() => setSort({ key: c.k!, dir: sort.key === c.k ? ((-sort.dir) as 1 | -1) : c.numeric || c.k === "conf" ? -1 : 1 })}
                >
                  {c.label}
                  {sort.key === c.k && (sort.dir === 1 ? <CaretUp size={11} weight="bold" /> : <CaretDown size={11} weight="bold" />)}
                </button>
              ) : (
                c.label
              )}
            </div>
          ))}
        </div>
        {rows.length === 0 ? (
          <div className="empty">
            <b style={{ color: "var(--text)" }}>No calls match these filters</b>
            <span>Loosen a filter or reset them in the left panel.</span>
          </div>
        ) : (
          <div className="tbody" role="rowgroup" style={{ height: v.getTotalSize(), position: "relative" }}>
            {v.getVirtualItems().map((vi) => {
              const t = rows[vi.index];
              return (
                <div
                  key={t.i}
                  role="row"
                  className="trow"
                  aria-selected={selected === t.i}
                  style={{ transform: `translateY(${vi.start}px)` }}
                  onClick={() => select(selected === t.i ? null : t.i)}
                >
                  <div>
                    <StarButton on={shortlist.has(t.id)} onClick={() => toggleShort(t.id)} label={t.bn} />
                  </div>
                  <div className="cell-main">
                    <div className="t1" title={t.bn}>
                      {t.bn}
                    </div>
                    <div className="t2">
                      <span className="mono">{t.g === "any" ? "" : t.g}</span> {ds.groupLabel.get(t.g)}
                      {t.bN > 1 && ` · ${t.bN} predicted calls`}
                    </div>
                  </div>
                  <div className="mono">{t.c}</div>
                  <div className="badges">
                    {t.lens.map((l) => (
                      <LensBadge key={l} lens={l} pre={t.pre} />
                    ))}
                    {t.ew && <EarlyWarning />}
                  </div>
                  <div style={{ fontSize: 12.5 }}>{windowLabel(t)}</div>
                  <div>
                    <Meter v={t.p12} label="Chance of a call" />
                  </div>
                  <div>{t.keep != null ? <Meter v={t.keep} color="var(--lens-watch)" label="Incumbent keeps" /> : <span className="muted" style={{ fontSize: 12 }}>no incumbent</span>}</div>
                  <div className="num" style={{ textAlign: "right" }}>
                    {eur(t.v)}
                  </div>
                  <div style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontSize: 12.5 }} title={t.inc ?? ""}>
                    {t.inc ?? <span className="muted">–</span>}
                  </div>
                  <div>
                    <Conf c={t.conf} />
                  </div>
                  <div className="num" style={{ textAlign: "right", fontWeight: 500 }}>
                    {Math.round(pr[t.i] * 100)}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}

function WeightsPopover({ onClose }: { onClose: () => void }) {
  const { weights, setWeights } = useStore();
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const on = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && onClose();
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    setTimeout(() => addEventListener("mousedown", on));
    addEventListener("keydown", key);
    return () => {
      removeEventListener("mousedown", on);
      removeEventListener("keydown", key);
    };
  }, [onClose]);
  const rows: [keyof Weights, string, string][] = [
    ["call", "Call likely", "Chance of a call in 12 months"],
    ["open", "Open field", "1 − chance the incumbent keeps"],
    ["value", "Value", "Estimated value (log scale)"],
    ["evidence", "Evidence", "Signals, a PIN, brief confidence"],
  ];
  return (
    <div className="popover" ref={ref} role="dialog" aria-label="Ranking weights" style={{ top: 36 }}>
      <h4>Ranking weights</h4>
      <p className="helper" style={{ marginTop: 0, marginBottom: 8 }}>
        The Priority column and the default sort follow these weights. They are saved in this browser.
      </p>
      {rows.map(([k, label, help]) => (
        <label key={k} className="row" title={help}>
          <span>{label}</span>
          <input type="range" min={0} max={2} step={0.1} value={weights[k]} onChange={(e) => setWeights({ ...weights, [k]: +e.target.value })} />
          <output className="num">{weights[k].toFixed(1)}</output>
        </label>
      ))}
      <div style={{ display: "flex", gap: 6, marginTop: 8, flexWrap: "wrap" }}>
        <button className="btn" onClick={() => setWeights({ call: 1, open: 0, value: 0, evidence: 0 })}>Most likely</button>
        <button className="btn" onClick={() => setWeights({ call: 0.6, open: 1.4, value: 0.2, evidence: 0.1 })}>Most open</button>
        <button className="btn" onClick={() => setWeights({ call: 0.6, open: 0.6, value: 1.4, evidence: 0 })}>Biggest</button>
        <button className="btn" onClick={() => setWeights(DEFAULT_WEIGHTS)}>Default</button>
      </div>
    </div>
  );
}
