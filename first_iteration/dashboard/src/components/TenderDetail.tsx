import { useEffect, useMemo, useState, type CSSProperties } from "react";
import {
  ArrowSquareOut, Bell, CalendarBlank, ChartLineUp, ClockCounterClockwise, Coins, FileText, Flag, Graph, Hammer,
  Handshake, Leaf, Megaphone, PencilSimple, Sparkle, Storefront, Sun, Trophy, UserPlus, X, SquaresFour, Buildings,
} from "@phosphor-icons/react";
import type { BriefLine, Shard, Tender } from "../data";
import { loadShard } from "../data";
import { eur, LENS_META, pct, SIGNAL_LABEL, tedUrl, windowLabel } from "../model";
import { useStore } from "../store";
import { Conf, EarlyWarning, LensBadge, Meter, StarButton } from "./ui";
import { countryName } from "./FilterRail";

const SIG_ICON: Record<string, typeof Bell> = {
  buying_cycle: ClockCounterClockwise,
  last_award: Trophy,
  contract_end: CalendarBlank,
  season: Sun,
  modifications: PencilSimple,
  central_framework: Buildings,
  eu_funds: Coins,
  pin: Megaphone,
  pre_medtech: Hammer,
  new_buyer: UserPlus,
  imaging_cycle: ChartLineUp,
  recent_call_national: Flag,
  direct_award: Handshake,
  new_category: SquaresFour,
  pin_national: Megaphone,
};

type Tab = "why" | "brief" | "competition";

export default function TenderDetail({ t }: { t: Tender }) {
  const { ds, select, shortlist, toggleShort, openGraph, toast } = useStore();
  // shortcuts while a call is open: s shortlist, g graph, Esc close
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "Escape") select(null);
      else if (e.key === "g") openGraph({ kind: "t", i: t.i });
      else if (e.key === "s") {
        toggleShort(t.id);
        toast(shortlist.has(t.id) ? "Removed from shortlist" : "Added to shortlist");
      }
    };
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, [t, select, openGraph, toggleShort, toast, shortlist]);
  const [tab, setTab] = useState<Tab>("why");
  const [shard, setShard] = useState<Shard | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => {
    let live = true;
    loadShard(t.bi).then((s) => live && setShard(s), () => live && setErr(true));
    return () => {
      live = false;
    };
  }, [t.bi]);

  return (
    <aside className="detail" aria-label={`Details for ${t.bn}`}>
      <div className="detail-head">
        <div className="row1">
          <h2>{t.bn}</h2>
          <button className="icon-btn" aria-label="Show this call in the graph" title="Show in the graph (g)" onClick={() => openGraph({ kind: "t", i: t.i })}>
            <Graph size={18} />
          </button>
          <StarButton on={shortlist.has(t.id)} onClick={() => toggleShort(t.id)} label={t.bn} />
          <button className="icon-btn" aria-label="Close details" onClick={() => select(null)}>
            <X size={15} />
          </button>
        </div>
        <div className="sub">
          {countryName(t.c)}
          {t.n2 ? ` · ${t.n2}` : ""} · <span className="mono">{t.g === "any" ? "" : t.g}</span> {ds.groupLabel.get(t.g)}
        </div>
        <div className="badges" style={{ marginTop: 8, flexWrap: "wrap" }}>
          {t.lens.map((l) => (
            <LensBadge key={l} lens={l} pre={t.pre} />
          ))}
          {t.ew && <EarlyWarning />}
          <span className="muted" style={{ fontSize: 13.5 }}>
            {t.dt}
          </span>
        </div>
        <div className="kpis">
          <div className="kpi">
            <div className="k">Chance of a call</div>
            <div className="v">{pct(t.p12)}</div>
          </div>
          <div className="kpi">
            <div className="k">Incumbent keeps</div>
            <div className="v">{t.keep == null ? "–" : pct(t.keep)}</div>
          </div>
          <div className="kpi">
            <div className="k">Est. value</div>
            <div className="v">{eur(t.v)}</div>
          </div>
          <div className="kpi">
            <div className="k">Window</div>
            <div className="v" style={{ fontSize: 14, paddingTop: 2 }} title={windowLabel(t)}>
              {windowLabel(t)}
            </div>
          </div>
        </div>
      </div>
      <div className="subtabs" role="tablist">
        {(
          [
            ["why", "Why"],
            ["brief", "Call brief"],
            ["competition", "Competition"],
          ] as [Tab, string][]
        ).map(([k, l]) => (
          <button key={k} role="tab" className="subtab" aria-selected={tab === k} onClick={() => setTab(k)}>
            {l}
          </button>
        ))}
      </div>
      <div className="detail-body" role="tabpanel">
        {tab === "why" && <Why t={t} shard={shard} />}
        {tab === "brief" && <Brief t={t} lines={shard?.briefs[t.id]} loading={!shard && !err} />}
        {tab === "competition" && <Competition t={t} shard={shard} />}
        {err && (
          <p className="callout" role="alert">
            The graph shard for this buyer could not be loaded. Rerun <code>python run.py dashboard_data</code>.
          </p>
        )}
      </div>
    </aside>
  );
}

function Why({ t, shard }: { t: Tender; shard: Shard | null }) {
  const evidence = useMemo(() => {
    if (!shard) return new Map<string, { name: string; url: string; date?: string; kind?: string }[]>();
    const byId = new Map(shard.nodes.map((n) => [n.id, n]));
    const out = new Map<string, { name: string; url: string; date?: string; kind?: string }[]>();
    const sigs = shard.edges.filter((e) => e.type === "TRIGGERED_BY" && e.s === t.id).map((e) => e.d);
    for (const s of sigs) {
      const kind = String(byId.get(s)?.a.kind ?? "");
      const notes = shard.edges
        .filter((e) => e.type === "EVIDENCED_BY" && e.s === s)
        .map((e) => byId.get(e.d))
        .filter(Boolean)
        .map((n) => ({ name: n!.name, url: String(n!.a.url ?? ""), date: n!.a.date as string | undefined, kind: n!.a.notice_kind as string | undefined }));
      out.set(kind, notes);
    }
    return out;
  }, [shard, t.id]);

  return (
    <>
      <div className="section-title">What points to this call</div>
      <ul className="signal-list">
        {t.sig.map((s, k) => {
          const kind = t.sk[k] ?? "";
          const I = SIG_ICON[kind] ?? Sparkle;
          const ev = evidence.get(kind) ?? [];
          return (
            <li key={k}>
              <span className="ico" aria-hidden>
                <I size={15} weight="bold" />
              </span>
              <div style={{ minWidth: 0 }}>
                <div className="kind">{SIGNAL_LABEL[kind] ?? kind}</div>
                <div>{s}</div>
                {ev.length > 0 && (
                  <div className="src" style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                    {ev.slice(0, 4).map((n) => (
                      <a key={n.url} className="src-chip" href={n.url} target="_blank" rel="noreferrer" title={`${n.name}${n.date ? ` · ${n.date}` : ""}`}>
                        {n.kind ?? "notice"} {n.date?.slice(0, 7)} <ArrowSquareOut size={10} style={{ verticalAlign: -1 }} aria-hidden />
                      </a>
                    ))}
                    {ev.length > 4 && <span className="muted" style={{ fontSize: 12.5 }}>+{ev.length - 4}</span>}
                  </div>
                )}
              </div>
            </li>
          );
        })}
      </ul>
      <p className="helper">
        {t.nEv} evidence notices · {t.sk.length} signals
        {t.cad ? ` · buys about every ${t.cad} months` : ""}
        {t.last ? ` · last call ${t.last}` : ""}
      </p>
      {t.pin && (
        <>
          <div className="section-title">Announced</div>
          <div className="callout accent">
            <Megaphone size={14} style={{ verticalAlign: -2, marginRight: 6 }} aria-hidden />
            {t.pin}
          </div>
        </>
      )}
      {t.ctx && (
        <>
          <div className="section-title">Context</div>
          <div className="callout">{t.ctx}</div>
        </>
      )}
      <div className="section-title">Deal type</div>
      <div className="callout" style={{ "--lens": LENS_META[t.lens[0]].color } as CSSProperties}>
        <b>{LENS_META[t.lens[0]].label}.</b> {LENS_META[t.lens[0]].blurb}
      </div>
    </>
  );
}

const FIELD_LABEL: Record<string, string> = {
  timeline: "Timeline",
  announced: "Announced",
  procedure: "Procedure",
  lots: "Lots",
  cpv: "CPV codes",
  award: "Award",
  selection: "Selection",
  value: "Value",
  contract: "Contract",
  regulation: "Regulation",
  requirements: "Requirements",
};

function Brief({ t, lines, loading }: { t: Tender; lines?: BriefLine[]; loading: boolean }) {
  if (loading)
    return (
      <div style={{ display: "grid", gap: 10 }}>
        {[0, 1, 2, 3, 4].map((k) => (
          <div key={k} className="skeleton" style={{ height: 36 }} />
        ))}
      </div>
    );
  if (!lines)
    return (
      <div className="empty">
        <FileText size={28} aria-hidden />
        <b style={{ color: "var(--text)" }}>No call brief</b>
        <span>{t.pre ? "Pre-medtech leads have no CPV group yet, so the call cannot be drafted." : "No brief was drafted for this call."}</span>
      </div>
    );
  const text = lines.map((l) => `- ${l.t}`).join("\n");
  return (
    <>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
        <Conf c={t.conf} />
        <span className="helper" style={{ margin: 0 }}>
          Each line comes from the first source that has it: the buyer's own calls, then its PIN, the country, Europe.
        </span>
      </div>
      {lines.map((l, k) => (
        <div key={k} className="brief-line">
          <div className="f">{FIELD_LABEL[l.f] ?? l.f}</div>
          <div>
            <div>{l.t}</div>
            {l.ex && <div className="example">“{l.ex}”</div>}
            <div className="src">
              {l.lv && <span className={`level ${/buyer/.test(l.lv) ? "buyer" : /PIN/i.test(l.lv) ? "pin" : ""}`}>{l.lv}</span>}
              {l.src.map((s) => (
                <a key={s} className="src-chip" href={tedUrl(s)} target="_blank" rel="noreferrer">
                  {s.startsWith("http") ? new URL(s).hostname.replace("www.", "") : s}
                </a>
              ))}
            </div>
          </div>
        </div>
      ))}
      <button className="btn" style={{ marginTop: 12 }} onClick={() => navigator.clipboard?.writeText(`${t.bn} (${t.c}), ${t.g}\n${text}`)}>
        <FileText size={14} aria-hidden /> Copy brief as text
      </button>
    </>
  );
}

function Competition({ t, shard }: { t: Tender; shard: Shard | null }) {
  const { ds, openCompany } = useStore();
  const fit = useMemo(() => {
    const rows = ds.feed.byTender.get(t.i) ?? [];
    return rows
      .filter((r) => !ds.feed.own[r])
      .map((r) => ({ c: ds.feed.c[r], rel: ds.feed.rel[r] ?? 0, sup: ds.feed.sup[r] }))
      .sort((a, b) => b.rel - a.rel)
      .slice(0, 10);
  }, [ds, t.i]);
  const reasons = useMemo(() => {
    const m = new Map<string, string>();
    if (!shard) return m;
    const byId = new Map(shard.nodes.map((n) => [n.id, n.name]));
    for (const e of shard.edges) if (e.type === "RELEVANT_TO" && e.d === t.id && e.a?.reason) m.set(byId.get(e.s) ?? "", String(e.a.reason));
    return m;
  }, [shard, t.id]);
  const boughtFrom = useMemo(() => {
    if (!shard) return [];
    const byId = new Map(shard.nodes.map((n) => [n.id, n.name]));
    return shard.edges
      .filter((e) => e.type === "BOUGHT_FROM" && e.s === `B|${ds.tenders[t.i].id.slice(2).split("#")[0]}`)
      .map((e) => ({ name: byId.get(e.d) ?? e.d, wins: Number(e.a?.wins ?? 0), last: String(e.a?.last_win ?? ""), groups: String(e.a?.groups ?? "") }))
      .sort((a, b) => b.wins - a.wins)
      .slice(0, 8);
  }, [shard, t, ds]);
  const nameBtn = (name: string) => {
    const ci = ds.feed.companyByName.get(name);
    return ci == null ? (
      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{name}</span>
    ) : (
      <button className="name" onClick={() => openCompany(ci)} title={`Open ${name}'s view`}>
        {name}
      </button>
    );
  };
  return (
    <>
      <div className="section-title">Incumbent</div>
      {t.inc ? (
        <div className="rank-row" style={{ background: "var(--surface-2)", border: "1px solid var(--border)" }}>
          {nameBtn(t.inc)}
          <Meter v={t.keep} color="var(--lens-watch)" label="Chance the incumbent keeps" />
        </div>
      ) : (
        <p className="helper">No incumbent: {t.lens.includes("new_buyer") ? "the buyer is new to medtech" : t.lens.includes("new_field") ? "the buyer never bought in this group" : "none identified"}.</p>
      )}
      {t.pNew != null && <p className="helper">Chance a supplier new to this buyer and group wins: {pct(t.pNew)}{t.sbr != null ? ` · single-bid rate ${pct(t.sbr)}` : ""}.</p>}
      {t.win.length > 0 && (
        <>
          <div className="section-title">Most likely winners (step 3)</div>
          <div className="rank-list">
            {t.win.map(([n, p]) => (
              <div className="rank-row" key={n}>
                {nameBtn(n)}
                <Meter v={p} color="var(--node-company)" label={`${n} wins`} />
              </div>
            ))}
          </div>
        </>
      )}
      {fit.length > 0 && (
        <>
          <div className="section-title">Best-fitting suppliers (step 4)</div>
          <div className="rank-list">
            {fit.map((r) => {
              const name = ds.feed.companies[r.c].name;
              return (
                <div key={r.c} title={reasons.get(name)}>
                  <div className="rank-row">
                    {nameBtn(name)}
                    <Meter v={r.rel / (fit[0]?.rel || 1)} color="var(--primary)" label={`${name} relevance`} text={pct(r.rel, 1)} />
                  </div>
                  {reasons.get(name) && <div className="helper" style={{ margin: "-2px 6px 4px" }}>{reasons.get(name)}</div>}
                </div>
              );
            })}
          </div>
          <p className="helper">Relevance is step 4's score that the supplier bids and wins here; bars are scaled to the best fit.</p>
        </>
      )}
      {boughtFrom.length > 0 && (
        <>
          <div className="section-title">The buyer has bought from</div>
          <div className="rank-list">
            {boughtFrom.map((b) => (
              <div className="rank-row" key={b.name} style={{ gridTemplateColumns: "1fr auto" }}>
                {nameBtn(b.name)}
                <span className="muted" style={{ fontSize: 13.5 }}>
                  <Storefront size={12} style={{ verticalAlign: -1 }} aria-hidden /> {b.wins} wins · last {b.last.slice(0, 7)} · {b.groups}
                </span>
              </div>
            ))}
          </div>
        </>
      )}
      {!shard && <div className="skeleton" style={{ height: 120, marginTop: 12 }} />}
      <p className="helper" style={{ marginTop: 14 }}>
        <Leaf size={12} style={{ verticalAlign: -1 }} aria-hidden /> Supplier keys are matched across countries, so a sister company may appear.
      </p>
    </>
  );
}
