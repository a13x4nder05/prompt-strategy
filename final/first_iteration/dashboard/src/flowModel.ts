// Builds the column ("lineage") view of the knowledge graph around a call, a buyer or a company.
// Each column is a role in the story, left to right: evidence -> signals -> the call -> buyer -> suppliers.
import type { Dataset, GNode, Lens, Shard, Tender } from "./data";
import { loadShard } from "./data";
import type { Focus } from "./store";
import { eur, LENS_META, pct, SIGNAL_LABEL, windowLabel } from "./model";

export type Tone = "navy" | "teal" | "amber" | "red" | "green" | "gray";
export interface Badge {
  text: string;
  tone: Tone;
}
export interface FRow {
  id: string;
  label: string;
  value?: string;
  badge?: Badge;
  focus?: Focus;
  href?: string;
  title?: string;
  onClick?: () => void;
}
export interface FCard {
  id: string;
  kind: "tender" | "buyer" | "company" | "signal" | "notice" | "context" | "list" | "country";
  title: string;
  subtitle?: string;
  count?: number;
  badges?: Badge[];
  rows?: FRow[];
  open?: boolean;
  main?: boolean;
  focus?: Focus;
  onClick?: () => void; // e.g. select a country in the overview; `focus` then becomes a secondary "open" button
  selected?: boolean;
  bar?: Record<string, number>; // deal-type mix bar (counts by lens)
  href?: string;
  more?: string;
}
export interface FColumn {
  title: string;
  hint: string;
  wide?: boolean;
  cards: FCard[];
}
export interface FLink {
  from: string;
  to: string;
  kind: "fact" | "predicted";
}
export interface FModel {
  kind: Focus["kind"];
  title: string;
  subtitle: string;
  columns: FColumn[];
  links: FLink[];
}

const LENS_TONE: Record<Lens, Tone> = { open_renewal: "navy", new_field: "teal", new_buyer: "amber", watch: "gray" };
export const lensBadges = (t: Tender): Badge[] => [
  ...t.lens.map((l) => ({ text: l === "new_buyer" && t.pre ? "Pre-medtech" : LENS_META[l].label, tone: LENS_TONE[l] })),
  ...(t.ew ? [{ text: "Early warning", tone: "red" as Tone }] : []),
  ...(t.pin ? [{ text: "Announced (PIN)", tone: "teal" as Tone }] : []),
];
const buyerId = (t: Tender) => `B|${t.id.slice(2, t.id.lastIndexOf("#"))}`;
const groupName = (ds: Dataset, t: Tender) => (t.g === "any" ? "Any medtech (first call)" : `${t.g} ${ds.groupLabel.get(t.g) ?? ""}`);
const companyFocus = (ds: Dataset, name: string): Focus | undefined => {
  const ci = ds.feed.companyByName.get(name);
  return ci == null ? undefined : { kind: "c", i: ci };
};
const NOTICE_KIND: Record<string, string> = {
  call: "Call for tender",
  award: "Contract award",
  pin: "Prior information notice",
  change: "Change notice",
  direct: "Direct award (VEAT)",
  other: "Notice",
};
const keepTone = (k: number | null): Tone => (k == null ? "gray" : k < 0.25 ? "green" : k < 0.5 ? "amber" : "red");

/** A compact card for a predicted call, used in the buyer and company views. */
function callCard(ds: Dataset, t: Tender, id: string, extra: FRow[] = []): FCard {
  return {
    id,
    kind: "tender",
    title: groupName(ds, t),
    subtitle: t.bn,
    badges: lensBadges(t),
    focus: { kind: "t", i: t.i },
    open: false,
    rows: [
      { id: `${id}:p`, label: "Chance of a call (12 mo)", value: pct(t.p12) },
      { id: `${id}:w`, label: "Expected", value: windowLabel(t) },
      { id: `${id}:k`, label: "Incumbent keeps", value: t.keep == null ? "no incumbent" : pct(t.keep), badge: t.keep == null ? undefined : { text: t.keep < 0.25 ? "weak" : t.keep < 0.5 ? "open" : "strong", tone: keepTone(t.keep) } },
      ...extra,
    ],
  };
}

// ---------------------------------------------------------------------------------------------
export async function buildTender(ds: Dataset, ti: number): Promise<FModel> {
  const t = ds.tenders[ti];
  const sh = await loadShard(t.bi);
  const byId = new Map(sh.nodes.map((n) => [n.id, n]));
  const links: FLink[] = [];
  const tid = `t:${t.id}`;

  // signals and the notices behind them
  const sigNodes = sh.edges.filter((e) => e.type === "TRIGGERED_BY" && e.s === t.id).map((e) => byId.get(e.d)).filter(Boolean) as GNode[];
  const noticeCards = new Map<string, FCard>();
  const signalCards: FCard[] = [];
  for (const s of sigNodes) {
    const kind = String(s.a.kind ?? "");
    const ns = sh.edges.filter((e) => e.type === "EVIDENCED_BY" && e.s === s.id).map((e) => byId.get(e.d)).filter(Boolean) as GNode[];
    const sid = `s:${s.id}`;
    signalCards.push({ id: sid, kind: "signal", title: SIGNAL_LABEL[kind] ?? kind, subtitle: s.name, count: ns.length || undefined });
    links.push({ from: sid, to: tid, kind: "fact" });
    for (const n of ns.slice(0, 3)) {
      const nid = `n:${n.id}`;
      if (!noticeCards.has(nid) && noticeCards.size < 14) {
        const src = String(n.a.source ?? "TED");
        noticeCards.set(nid, {
          id: nid,
          kind: "notice",
          title: `${NOTICE_KIND[String(n.a.notice_kind ?? "other")] ?? "Notice"} · ${String(n.a.date ?? "").slice(0, 7)}`,
          subtitle: n.name,
          href: typeof n.a.url === "string" ? n.a.url : undefined,
          badges: [{ text: src === "TED" ? "TED" : "National portal", tone: "gray" }],
        });
      }
      if (noticeCards.has(nid)) links.push({ from: nid, to: sid, kind: "fact" });
    }
  }

  // the call itself
  const main: FCard = {
    id: tid,
    kind: "tender",
    main: true,
    title: t.bn,
    subtitle: groupName(ds, t),
    badges: lensBadges(t),
    open: true,
    rows: [
      { id: `${tid}:w`, label: "Expected publication", value: windowLabel(t) },
      { id: `${tid}:p`, label: "Chance of a call (12 mo)", value: pct(t.p12) },
      { id: `${tid}:k`, label: "Incumbent keeps", value: t.keep == null ? "no incumbent" : pct(t.keep), badge: t.keep == null ? undefined : { text: t.keep < 0.25 ? "weak" : t.keep < 0.5 ? "open" : "strong", tone: keepTone(t.keep) } },
      ...(t.pNew != null ? [{ id: `${tid}:n`, label: "A new supplier wins", value: pct(t.pNew) }] : []),
      { id: `${tid}:v`, label: "Estimated value", value: t.v ? `${eur(t.v)} (${eur(t.vLo)}–${eur(t.vHi)})` : "–" },
      ...(t.proc ? [{ id: `${tid}:pr`, label: "Procedure", value: t.proc.replace(/^Open procedure/, "Open") }] : []),
      ...(t.award ? [{ id: `${tid}:a`, label: "Award", value: t.award.length > 40 ? `${t.award.slice(0, 38)}…` : t.award, title: t.award }] : []),
      { id: `${tid}:c`, label: "Call brief confidence", value: t.conf ?? "no brief", badge: t.conf ? { text: t.conf, tone: t.conf === "high" ? "green" : t.conf === "medium" ? "amber" : "gray" } : undefined },
    ],
  };

  // the buyer, its other calls, and context
  const bid = buyerId(t);
  const others = ds.tenders.filter((x) => x.bi === t.bi && x.i !== t.i).sort((a, b) => (b.p12 ?? 0) - (a.p12 ?? 0));
  const buyer: FCard = {
    id: `b:${bid}`,
    kind: "buyer",
    title: t.bn,
    subtitle: `${t.region ?? t.c} · ${t.bN} predicted call${t.bN > 1 ? "s" : ""} in 2027`,
    focus: { kind: "b", i: t.bi },
    count: others.length || undefined,
    open: others.length > 0 && others.length <= 8,
    rows: others.slice(0, 12).map((x) => ({
      id: `bt:${x.id}`,
      label: groupName(ds, x),
      value: pct(x.p12),
      badge: { text: LENS_META[x.lens[0]].label, tone: LENS_TONE[x.lens[0]] },
      focus: { kind: "t", i: x.i },
    })),
    more: others.length > 12 ? `+${others.length - 12} more calls` : undefined,
  };
  links.push({ from: tid, to: buyer.id, kind: "fact" });
  const ctx: FCard[] = [];
  for (const e of sh.edges.filter((e) => (e.type === "HAS_CONTEXT" && e.s === t.id) || (e.type === "FUNDED_BY" && e.s === bid))) {
    const n = byId.get(e.d);
    if (!n || ctx.length >= 4) continue;
    const id = `x:${n.id}`;
    ctx.push({
      id,
      kind: "context",
      title: String(n.a.source ?? "Context") === "RRF" ? "EU recovery funds (RRF)" : String(n.a.source ?? "Context") === "COCIR" ? "Installed equipment age (COCIR)" : String(n.a.source ?? n.name),
      subtitle: typeof n.a.text === "string" ? n.a.text : n.name,
      href: typeof n.a.url === "string" ? n.a.url : undefined,
    });
    links.push({ from: e.type === "FUNDED_BY" ? buyer.id : tid, to: id, kind: "fact" });
  }

  // suppliers: incumbent, likely winners, best fits, past suppliers
  const sup: FCard[] = [];
  if (t.inc) {
    sup.push({
      id: "inc",
      kind: "company",
      title: t.inc,
      subtitle: "Current supplier (incumbent)",
      focus: companyFocus(ds, t.inc),
      badges: t.keep != null ? [{ text: `keeps ${pct(t.keep)}`, tone: keepTone(t.keep) }] : undefined,
    });
    links.push({ from: tid, to: "inc", kind: "fact" });
  }
  if (t.win.length) {
    sup.push({
      id: "win",
      kind: "list",
      title: "Most likely winners",
      subtitle: "Step 3 link model: chance each one wins",
      open: true,
      rows: t.win.slice(0, 6).map(([n, p]) => ({ id: `w:${n}`, label: n, value: p == null ? "" : pct(p, 1), focus: companyFocus(ds, n) })),
    });
    for (const [n] of t.win.slice(0, 6)) links.push({ from: tid, to: `w:${n}`, kind: "predicted" });
  }
  const fit = (ds.feed.byTender.get(t.i) ?? [])
    .filter((r) => !ds.feed.own[r])
    .map((r) => ({ name: ds.feed.companies[ds.feed.c[r]].name, rel: ds.feed.rel[r] ?? 0 }))
    .sort((a, b) => b.rel - a.rel)
    .slice(0, 6);
  if (fit.length) {
    const reasons = new Map<string, string>();
    for (const e of sh.edges) if (e.type === "RELEVANT_TO" && e.d === t.id && e.a?.reason) reasons.set(byId.get(e.s)?.name ?? "", String(e.a.reason));
    sup.push({
      id: "fit",
      kind: "list",
      title: "Best-fitting suppliers",
      subtitle: "Step 4 match: who is likely to bid",
      open: true,
      rows: fit.map((f) => ({ id: `f:${f.name}`, label: f.name, value: pct(f.rel, 1), focus: companyFocus(ds, f.name), title: reasons.get(f.name) })),
    });
    for (const f of fit) links.push({ from: tid, to: `f:${f.name}`, kind: "predicted" });
  }
  const bought = sh.edges
    .filter((e) => e.type === "BOUGHT_FROM" && e.s === bid)
    .map((e) => ({ name: byId.get(e.d)?.name ?? e.d, wins: Number(e.a?.wins ?? 0), last: String(e.a?.last_win ?? ""), groups: String(e.a?.groups ?? "") }))
    .sort((a, b) => b.wins - a.wins)
    .slice(0, 6);
  if (bought.length) {
    sup.push({
      id: "bought",
      kind: "list",
      title: "The buyer has bought from",
      subtitle: "Award history (TED and national records)",
      open: false,
      count: bought.length,
      rows: bought.map((b) => ({ id: `h:${b.name}`, label: b.name, value: `${b.wins} wins`, title: `last win ${b.last.slice(0, 7)} · groups ${b.groups}`, focus: companyFocus(ds, b.name) })),
    });
    for (const b of bought) links.push({ from: buyer.id, to: `h:${b.name}`, kind: "fact" });
  }

  return {
    kind: "t",
    title: t.bn,
    subtitle: groupName(ds, t),
    links,
    columns: [
      { title: "Evidence", hint: "Published notices the signals were read from", cards: [...noticeCards.values()] },
      { title: "Signals", hint: "Why a call is expected", cards: signalCards },
      { title: "Predicted call", hint: "What, when and how likely", cards: [main], wide: true },
      { title: "Buyer & context", hint: "Who calls it, its other 2027 calls", cards: [buyer, ...ctx] },
      { title: "Suppliers", hint: "Who holds it now and who could win", cards: sup },
    ],
  };
}

// ---------------------------------------------------------------------------------------------
export async function buildBuyer(ds: Dataset, bi: number): Promise<FModel> {
  const sh: Shard = await loadShard(bi);
  const calls = ds.tenders.filter((x) => x.bi === bi).sort((a, b) => (b.p12 ?? 0) - (a.p12 ?? 0));
  const t0 = calls[0];
  const bid = buyerId(t0);
  const byId = new Map(sh.nodes.map((n) => [n.id, n]));
  const links: FLink[] = [];
  const lensCount = new Map<Lens, number>();
  for (const c of calls) lensCount.set(c.lens[0], (lensCount.get(c.lens[0]) ?? 0) + 1);
  const buyer: FCard = {
    id: `b:${bid}`,
    kind: "buyer",
    main: true,
    title: t0.bn,
    subtitle: `${t0.region ?? ""}${t0.region ? ", " : ""}${t0.c}`,
    open: true,
    rows: [
      { id: "b:n", label: "Predicted calls in 2027", value: String(calls.length) },
      ...[...lensCount.entries()].map(([l, n]) => ({ id: `b:l:${l}`, label: LENS_META[l].label, value: String(n), badge: { text: LENS_META[l].label, tone: LENS_TONE[l] } })),
      ...(t0.cad ? [{ id: "b:cad", label: "Buys in its main group about every", value: `${t0.cad} months` }] : []),
    ],
  };
  const bought = sh.edges
    .filter((e) => e.type === "BOUGHT_FROM" && e.s === bid)
    .map((e) => ({ name: byId.get(e.d)?.name ?? e.d, wins: Number(e.a?.wins ?? 0), last: String(e.a?.last_win ?? ""), groups: String(e.a?.groups ?? "") }))
    .sort((a, b) => b.wins - a.wins)
    .slice(0, 12);
  const hist: FCard = {
    id: "bought",
    kind: "list",
    title: "Suppliers it has bought from",
    subtitle: "Award history, most wins first",
    open: true,
    rows: bought.map((b) => ({ id: `h:${b.name}`, label: b.name, value: `${b.wins} wins`, title: `last win ${b.last.slice(0, 7)} · groups ${b.groups}`, focus: companyFocus(ds, b.name) })),
  };
  for (const b of bought) links.push({ from: `h:${b.name}`, to: buyer.id, kind: "fact" });
  const callCards = calls.slice(0, 14).map((c) => {
    const card = callCard(ds, c, `t:${c.id}`);
    links.push({ from: buyer.id, to: card.id, kind: "fact" });
    return card;
  });
  const incs = new Map<string, Tender[]>();
  for (const c of calls.slice(0, 14)) if (c.inc) incs.set(c.inc, [...(incs.get(c.inc) ?? []), c]);
  const incCard: FCard = {
    id: "incs",
    kind: "list",
    title: "Current suppliers of these calls",
    subtitle: "Incumbent, and its chance of keeping each",
    open: true,
    rows: [...incs.entries()].map(([n, ts]) => ({
      id: `i:${n}`,
      label: n,
      value: ts.length > 1 ? `${ts.length} calls` : `keeps ${pct(ts[0].keep)}`,
      badge: ts.length === 1 ? { text: (ts[0].keep ?? 1) < 0.25 ? "weak" : (ts[0].keep ?? 1) < 0.5 ? "open" : "strong", tone: keepTone(ts[0].keep) } : undefined,
      focus: companyFocus(ds, n),
    })),
  };
  for (const [n, ts] of incs) for (const c of ts) links.push({ from: `t:${c.id}`, to: `i:${n}`, kind: "fact" });
  return {
    kind: "b",
    title: t0.bn,
    subtitle: `Buyer · ${calls.length} predicted calls`,
    links,
    columns: [
      { title: "Past suppliers", hint: "Who has sold to this buyer", cards: bought.length ? [hist] : [] },
      { title: "Buyer", hint: "Where and how often it buys", cards: [buyer] },
      { title: "Predicted 2027 calls", hint: "Most likely first", cards: callCards, wide: true },
      { title: "Incumbents", hint: "Who holds these contracts now", cards: incs.size ? [incCard] : [] },
    ],
  };
}

// ---------------------------------------------------------------------------------------------
export function buildCompany(ds: Dataset, ci: number): FModel {
  const c = ds.feed.companies[ci];
  const rows = ds.feed.byCompany.get(ci) ?? [];
  const own = rows.filter((r) => ds.feed.own[r]).map((r) => ds.tenders[ds.feed.t[r]]).sort((a, b) => (a.keep ?? 1) - (b.keep ?? 1)).slice(0, 10);
  const opp = rows
    .filter((r) => !ds.feed.own[r])
    .map((r) => ({ t: ds.tenders[ds.feed.t[r]], rel: ds.feed.rel[r] ?? 0, ev: ds.feed.ev[r] ?? 0 }))
    .sort((a, b) => b.ev - a.ev)
    .slice(0, 10);
  const ev = rows.filter((r) => !ds.feed.own[r]).reduce((s, r) => s + (ds.feed.ev[r] ?? 0), 0);
  const links: FLink[] = [];
  const main: FCard = {
    id: "c:main",
    kind: "company",
    main: true,
    title: c.name,
    subtitle: c.eudamed ? "Registered in EUDAMED" : "Not found in EUDAMED (may be a distributor)",
    open: true,
    rows: [
      ...(c.home ? [{ id: "c:home", label: "Most of its feed is in", value: c.home }] : []),
      { id: "c:own", label: "Own renewals in 2027", value: String(rows.filter((r) => ds.feed.own[r]).length) },
      { id: "c:opp", label: "Opportunities it fits", value: String(rows.length - rows.filter((r) => ds.feed.own[r]).length) },
      { id: "c:ev", label: "Expected wins", value: ev.toFixed(1), title: "Sum of chance of a call × fit over its opportunities" },
    ],
  };
  const ownCards = own.map((t) => {
    const card = callCard(ds, t, `o:${t.id}`);
    card.title = t.bn;
    card.subtitle = groupName(ds, t);
    links.push({ from: main.id, to: card.id, kind: "fact" });
    return card;
  });
  const oppCards = opp.map(({ t, rel }) => {
    const card = callCard(ds, t, `a:${t.id}`, [{ id: `a:${t.id}:fit`, label: "Its fit (relevance)", value: pct(rel, 1) }]);
    card.title = t.bn;
    card.subtitle = groupName(ds, t);
    links.push({ from: main.id, to: card.id, kind: "predicted" });
    return card;
  });
  const comp = new Map<string, Set<string>>();
  for (const [prefix, t] of [...own.map((t) => ["o", t] as const), ...opp.map((o) => ["a", o.t] as const)]) {
    for (const [n] of [...t.win, ...t.bid].slice(0, 8)) {
      if (n === c.name) continue;
      comp.set(n, (comp.get(n) ?? new Set()).add(`${prefix}:${t.id}`));
    }
  }
  const top = [...comp.entries()].sort((a, b) => b[1].size - a[1].size).slice(0, 10);
  const compCard: FCard = {
    id: "comp",
    kind: "list",
    title: "Competitors on these calls",
    subtitle: "Likely winners or bidders on the same calls",
    open: true,
    rows: top.map(([n, s]) => ({ id: `k:${n}`, label: n, value: `${s.size} call${s.size > 1 ? "s" : ""}`, focus: companyFocus(ds, n) })),
  };
  for (const [n, s] of top) for (const card of s) links.push({ from: card, to: `k:${n}`, kind: "predicted" });
  return {
    kind: "c",
    title: c.name,
    subtitle: "Company",
    links,
    columns: [
      { title: "Company", hint: "Its 2027 position", cards: [main] },
      { title: "Renewals to defend", hint: "Contracts it holds, most at risk first", cards: ownCards },
      { title: "Calls to win", hint: "Best expected wins: chance × fit", cards: oppCards },
      { title: "Competitors", hint: "Who it will meet on these calls", cards: top.length ? [compCard] : [] },
    ],
  };
}

export function buildFlow(ds: Dataset, f: Focus): Promise<FModel> {
  if (f.kind === "o") throw new Error("the overview is built by buildOverview");
  if (f.kind === "t") return buildTender(ds, f.i);
  if (f.kind === "b") return buildBuyer(ds, f.i);
  return Promise.resolve(buildCompany(ds, f.i));
}

// ---------------------------------------------------------------------------------------------
// Overview: every country -> its buyers (institutions) -> their predicted calls (deals), for the filtered calls
export const COUNTRY_NAME: Record<string, string> = {
  AL: "Albania", AT: "Austria", BE: "Belgium", BG: "Bulgaria", CH: "Switzerland", CY: "Cyprus", CZ: "Czechia", DE: "Germany",
  DK: "Denmark", EE: "Estonia", EL: "Greece", ES: "Spain", FI: "Finland", FR: "France", GE: "Georgia", HR: "Croatia",
  HU: "Hungary", IE: "Ireland", IS: "Iceland", IT: "Italy", LI: "Liechtenstein", LT: "Lithuania", LU: "Luxembourg",
  LV: "Latvia", MD: "Moldova", MK: "North Macedonia", MT: "Malta", NL: "Netherlands", NO: "Norway", PL: "Poland",
  PT: "Portugal", RO: "Romania", SE: "Sweden", SI: "Slovenia", SK: "Slovakia", TR: "Türkiye",
};

export interface OverviewSel {
  countries: Set<string>;
  buyers: Set<number>;
  toggleCountry: (c: string) => void;
  toggleBuyer: (bi: number) => void;
}

const lensMix = (ts: Tender[]) => {
  const m: Record<string, number> = {};
  for (const t of ts) m[t.lens[0]] = (m[t.lens[0]] ?? 0) + 1;
  return m;
};

export function buildOverview(ds: Dataset, rows: Tender[], sel: OverviewSel, maxBuyers = 30, maxDeals = 40): FModel {
  const links: FLink[] = [];
  const byCountry = new Map<string, Tender[]>();
  for (const t of rows) byCountry.set(t.c, [...(byCountry.get(t.c) ?? []), t]);
  const countries = [...byCountry.entries()].sort((a, b) => Number(sel.countries.has(b[0])) - Number(sel.countries.has(a[0])) || b[1].length - a[1].length);
  const countryCards: FCard[] = countries.map(([c, ts]) => ({
    id: `oc:${c}`,
    kind: "country",
    title: COUNTRY_NAME[c] ?? c,
    subtitle: `${new Set(ts.map((t) => t.bi)).size} buyers · ${ts.length} calls`,
    count: ts.length,
    bar: lensMix(ts),
    onClick: () => sel.toggleCountry(c),
    selected: sel.countries.has(c),
  }));

  // buyers of the selected countries (all countries when none is selected), most promising first
  const inScope = sel.countries.size ? rows.filter((t) => sel.countries.has(t.c)) : rows;
  const byBuyer = new Map<number, Tender[]>();
  for (const t of inScope) byBuyer.set(t.bi, [...(byBuyer.get(t.bi) ?? []), t]);
  const score = (ts: Tender[]) => ts.reduce((s, t) => s + (t.p12 ?? 0) * (t.keep == null ? 0.7 : 1 - t.keep), 0);
  const buyers = [...byBuyer.entries()].sort((a, b) => score(b[1]) - score(a[1]));
  const shownBuyers = [...buyers.filter(([bi]) => sel.buyers.has(bi)), ...buyers.filter(([bi]) => !sel.buyers.has(bi))].slice(0, maxBuyers);
  const buyerCards: FCard[] = shownBuyers.map(([bi, ts]) => {
    links.push({ from: `oc:${ts[0].c}`, to: `ob:${bi}`, kind: "fact" });
    return {
      id: `ob:${bi}`,
      kind: "buyer",
      title: ts[0].bn,
      subtitle: `${ts[0].region ?? COUNTRY_NAME[ts[0].c] ?? ts[0].c} · ${ts.length} call${ts.length > 1 ? "s" : ""}`,
      count: ts.length,
      bar: lensMix(ts),
      onClick: () => sel.toggleBuyer(bi),
      focus: { kind: "b", i: bi },
      selected: sel.buyers.has(bi),
    };
  });

  // deals of the selected buyers (else of the buyers shown), most likely first
  const dealSource = sel.buyers.size ? shownBuyers.filter(([bi]) => sel.buyers.has(bi)) : shownBuyers;
  const deals = dealSource.flatMap(([, ts]) => ts).sort((a, b) => (b.p12 ?? 0) - (a.p12 ?? 0)).slice(0, maxDeals);
  const dealCards: FCard[] = deals.map((t) => {
    const card = callCard(ds, t, `od:${t.id}`);
    links.push({ from: `ob:${t.bi}`, to: card.id, kind: "fact" });
    return card;
  });
  const shownCalls = shownBuyers.reduce((s, [, ts]) => s + ts.length, 0);
  return {
    kind: "o",
    title: "All countries, buyers and deals",
    subtitle: `${rows.length.toLocaleString("en")} calls · ${byBuyer.size.toLocaleString("en")} buyers${sel.countries.size ? ` in ${[...sel.countries].map((c) => COUNTRY_NAME[c] ?? c).join(", ")}` : ""}`,
    links,
    columns: [
      { title: "Countries", hint: "Click to show a country's buyers (several allowed)", cards: countryCards },
      {
        title: "Buyers / institutions",
        hint: `${buyers.length > maxBuyers ? `Top ${maxBuyers} of ${buyers.length.toLocaleString("en")}` : `${buyers.length}`} by likely, open calls · click to show their deals`,
        cards: buyerCards,
      },
      {
        title: "Deals (predicted calls)",
        hint: deals.length < (sel.buyers.size ? dealSource.reduce((s, [, ts]) => s + ts.length, 0) : shownCalls) ? `The ${deals.length} most likely · click to open` : "Most likely first · click to open",
        cards: dealCards,
        wide: true,
      },
    ],
  };
}
