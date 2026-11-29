import { useEffect, useMemo, useRef, useState } from "react";
import { Buildings, ChartScatter, Graph, Keyboard, MagnifyingGlass, MapTrifold, Exam, Factory, Target, X } from "@phosphor-icons/react";
import { useStore, type View } from "../store";
import { LensBadge } from "./ui";

const TABS: { v: View; label: string; icon: typeof Target }[] = [
  { v: "backtest", label: "2025 backtest", icon: Target },
  { v: "explore", label: "Opportunities", icon: ChartScatter },
  { v: "map", label: "Map", icon: MapTrifold },
  { v: "graph", label: "Graph", icon: Graph },
  { v: "company", label: "Company view", icon: Factory },
  { v: "method", label: "Method & accuracy", icon: Exam },
];

export default function TopBar() {
  const { view, setView, ds } = useStore();
  const [help, setHelp] = useState(false);

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.metaKey || e.ctrlKey) return;
      if (e.key === "?") setHelp((h) => !h);
      if (["1", "2", "3", "4", "5", "6"].includes(e.key)) setView(TABS[+e.key - 1].v);
    };
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, [setView]);

  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" aria-hidden>
          <Target size={18} weight="bold" />
        </div>
        <div>
          <h1>Tender Foresight 2027</h1>
          <small>
            Which medtech tenders will be published in 2027, and where you can win · data to {ds.meta.cutoff}
          </small>
        </div>
      </div>
      <nav className="tabs" role="tablist" aria-label="Views">
        {TABS.map(({ v, label, icon: I }, k) => (
          <button key={v} role="tab" className="tab" aria-selected={view === v} onClick={() => setView(v)} title={`${label} (${k + 1})`}>
            <I size={16} weight={view === v ? "fill" : "regular"} aria-hidden />
            <span className="tab-label">{label}</span>
          </button>
        ))}
      </nav>
      <GlobalSearch />
      <div className="topbar-right">
        <button className="icon-btn" aria-label="Keyboard shortcuts" aria-pressed={help} onClick={() => setHelp((h) => !h)}>
          <Keyboard size={18} />
        </button>
      </div>
      {help && <HelpDialog onClose={() => setHelp(false)} />}
    </header>
  );
}

function HelpDialog({ onClose }: { onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.focus();
    const on = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, [onClose]);
  const rows: [string, string][] = [
    ["/", "Search buyers, tenders and companies"],
    ["1 – 6", "Switch view"],
    ["j / k  or  ↓ / ↑", "Next / previous tender in the table"],
    ["Enter", "Open the focused row"],
    ["s", "Add the open tender to the shortlist"],
    ["g", "Open the open tender in the graph"],
    ["Esc", "Close the detail panel or dialog"],
    ["?", "Show this list"],
  ];
  return (
    <div className="popover" role="dialog" aria-modal="false" aria-label="Keyboard shortcuts" tabIndex={-1} ref={ref} style={{ top: 50, right: 16, width: 360 }}>
      <div style={{ display: "flex", alignItems: "center", marginBottom: 8 }}>
        <h4 style={{ margin: 0 }}>Keyboard shortcuts</h4>
        <button className="icon-btn" style={{ marginLeft: "auto", width: 28, height: 28 }} aria-label="Close" onClick={onClose}>
          <X size={14} />
        </button>
      </div>
      <div className="help-grid">
        {rows.map(([k, v]) => (
          <div key={k} style={{ display: "contents" }}>
            <span className="kbd" style={{ justifySelf: "start" }}>
              {k}
            </span>
            <span>{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

type Hit = { kind: "tender" | "company" | "buyer"; i: number; label: string; sub: string };

function GlobalSearch() {
  const { ds, select, setView, openCompany, openGraph } = useStore();
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [cur, setCur] = useState(0);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (e.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA") {
        e.preventDefault();
        input.current?.focus();
      }
    };
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, []);

  const hits = useMemo<Hit[]>(() => {
    const s = q.trim().toLowerCase();
    if (s.length < 2) return [];
    const out: Hit[] = [];
    const seenBuyer = new Set<number>();
    for (const t of ds.tenders) {
      if (out.length >= 7) break;
      if (t.bn.toLowerCase().includes(s)) {
        out.push({ kind: "tender", i: t.i, label: t.bn, sub: `${t.c} · ${t.g} ${ds.groupLabel.get(t.g) ?? ""}` });
        seenBuyer.add(t.bi);
      }
    }
    const buyers: Hit[] = [];
    for (const t of ds.tenders) {
      if (buyers.length >= 3) break;
      if (!seenBuyer.has(t.bi) || buyers.some((b) => b.i === t.bi)) continue;
      buyers.push({ kind: "buyer", i: t.bi, label: t.bn, sub: `${t.bN} predicted call${t.bN > 1 ? "s" : ""} · graph` });
    }
    const comps: Hit[] = [];
    for (const c of ds.feed.companies) {
      if (comps.length >= 6) break;
      if (c.name.toLowerCase().includes(s)) comps.push({ kind: "company", i: c.i, label: c.name, sub: `${ds.feed.byCompany.get(c.i)?.length ?? 0} in feed` });
    }
    return [...out, ...buyers, ...comps];
  }, [q, ds]);

  const go = (h: Hit) => {
    if (h.kind === "tender") {
      select(h.i);
      setView("explore");
    } else if (h.kind === "company") openCompany(h.i);
    else openGraph({ kind: "b", i: h.i });
    setOpen(false);
    setQ("");
    input.current?.blur();
  };

  const groups: [string, Hit["kind"]][] = [
    ["Predicted calls", "tender"],
    ["Buyers in the graph", "buyer"],
    ["Companies", "company"],
  ];
  return (
    <div className="search" role="combobox" aria-expanded={open && hits.length > 0} aria-haspopup="listbox" aria-owns="search-list">
      <MagnifyingGlass size={16} aria-hidden />
      <input
        ref={input}
        value={q}
        placeholder="Search buyers, tenders, companies"
        aria-label="Search buyers, tenders and companies"
        aria-controls="search-list"
        aria-activedescendant={hits[cur] ? `hit-${cur}` : undefined}
        onChange={(e) => {
          setQ(e.target.value);
          setCur(0);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            setCur((c) => Math.min(c + 1, hits.length - 1));
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            setCur((c) => Math.max(c - 1, 0));
          } else if (e.key === "Enter" && hits[cur]) go(hits[cur]);
          else if (e.key === "Escape") {
            setQ("");
            input.current?.blur();
          }
        }}
      />
      {!q && <span className="kbd" aria-hidden>/</span>}
      {open && hits.length > 0 && (
        <div className="search-pop" id="search-list" role="listbox">
          {groups.map(([title, kind]) => {
            const hs = hits.map((h, k) => [h, k] as const).filter(([h]) => h.kind === kind);
            if (!hs.length) return null;
            return (
              <div key={kind} role="group" aria-label={title}>
                <div className="search-group">{title}</div>
                {hs.map(([h, k]) => (
                  <button
                    key={`${h.kind}${h.i}`}
                    id={`hit-${k}`}
                    role="option"
                    aria-selected={k === cur}
                    className="search-item"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => go(h)}
                    onMouseEnter={() => setCur(k)}
                  >
                    {h.kind === "company" ? <Factory size={15} aria-hidden /> : h.kind === "buyer" ? <Graph size={15} aria-hidden /> : <Buildings size={15} aria-hidden />}
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{h.label}</span>
                    {h.kind === "tender" && <LensBadge lens={ds.tenders[h.i].lens[0]} pre={ds.tenders[h.i].pre} />}
                    <span className="sub">{h.sub}</span>
                  </button>
                ))}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
