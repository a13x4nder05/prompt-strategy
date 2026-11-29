import type { Lens, Tender } from "./data";

export const LENS_META: Record<Lens, { label: string; short: string; blurb: string; color: string }> = {
  open_renewal: {
    label: "Open renewal",
    short: "Buys often; the current supplier is likely to lose it",
    blurb: "A buyer that calls often in this group, and whose incumbent is unlikely to keep the contract.",
    color: "var(--lens-open)",
  },
  new_field: {
    label: "New category",
    short: "Known buyer, first time in this product group",
    blurb: "A known medtech buyer expected to call in a CPV group it has never bought in.",
    color: "var(--lens-field)",
  },
  new_buyer: {
    label: "New buyer",
    short: "New to medtech tenders, or about to enter",
    blurb: "A buyer that is new to medtech tenders, or not yet in medtech but showing pre-medtech signals.",
    color: "var(--lens-buyer)",
  },
  watch: {
    label: "Watch list",
    short: "Likely call, but no clear opening",
    blurb: "Probable calls where the incumbent looks strong, the chance is below the deal threshold, or it is the incumbent's own renewal.",
    color: "var(--lens-watch)",
  },
};

export const SIGNAL_LABEL: Record<string, string> = {
  buying_cycle: "Buying cycle",
  last_award: "Last award",
  contract_end: "Contract end",
  season: "Season",
  modifications: "Modifications",
  central_framework: "Central framework",
  eu_funds: "EU funds",
  pin: "PIN / consultation",
  pre_medtech: "Pre-medtech",
  new_buyer: "New buyer",
  imaging_cycle: "Imaging cycle",
  recent_call_national: "National call",
  direct_award: "Direct award",
  new_category: "New category",
  pin_national: "National PIN",
};

export interface Weights {
  call: number;
  open: number;
  value: number;
  evidence: number;
}
export const DEFAULT_WEIGHTS: Weights = { call: 1, open: 1, value: 0.4, evidence: 0.2 };

/** How open the field is: 1 - P(incumbent keeps), or P(new supplier wins), or a neutral prior. */
export function openness(t: Tender): number {
  if (t.keep != null) return 1 - t.keep;
  if (t.pNew != null) return t.pNew;
  return t.lens.includes("new_buyer") || t.lens.includes("new_field") ? 0.85 : 0.5;
}

function valueScore(v: number | null): number {
  if (!v || v <= 0) return 0.3;
  return Math.max(0, Math.min(1, (Math.log10(v) - 4) / 3)); // EUR 10k -> 0, EUR 10M -> 1
}

function evidenceScore(t: Tender): number {
  const s = Math.min(1, t.sk.length / 6) * 0.6 + (t.pin ? 0.25 : 0) + (t.conf === "high" ? 0.15 : t.conf === "medium" ? 0.07 : 0);
  return Math.min(1, s);
}

export function priority(t: Tender, w: Weights): number {
  const tot = w.call + w.open + w.value + w.evidence || 1;
  return (w.call * (t.p12 ?? 0) + w.open * openness(t) + w.value * valueScore(t.v) + w.evidence * evidenceScore(t)) / tot;
}

export interface Filters {
  lenses: Lens[];
  countries: string[];
  groups: string[];
  months: [string, string] | null;
  pMin: number;
  keepMax: number;
  conf: string[];
  signals: string[];
  ewOnly: boolean;
  pinOnly: boolean;
  cadMax: number | null;
  valueMin: number;
  shortlistOnly: boolean;
  brush: { x0: number; x1: number; y0: number; y1: number } | null;
  q: string;
}

export const EMPTY_FILTERS: Filters = {
  lenses: [],
  countries: [],
  groups: [],
  months: null,
  pMin: 0,
  keepMax: 1,
  conf: [],
  signals: [],
  ewOnly: false,
  pinOnly: false,
  cadMax: null,
  valueMin: 0,
  shortlistOnly: false,
  brush: null,
  q: "",
};

export function windowMonths(t: Tender): [string, string] | null {
  return t.w0 && t.w1 ? [t.w0, t.w1] : null;
}

/** Returns a predicate; `skip` leaves one facet out (to count options of that facet). */
export function makePredicate(f: Filters, shortlist: Set<string>, skip?: keyof Filters) {
  const q = f.q.trim().toLowerCase();
  const cs = new Set(f.countries);
  const gs = new Set(f.groups);
  const ls = new Set(f.lenses);
  const conf = new Set(f.conf);
  return (t: Tender): boolean => {
    if (skip !== "lenses" && ls.size && !t.lens.some((l) => ls.has(l))) return false;
    if (skip !== "countries" && cs.size && !cs.has(t.c)) return false;
    if (skip !== "groups" && gs.size && !gs.has(t.g)) return false;
    if (skip !== "months" && f.months) {
      const w = windowMonths(t);
      if (!w || w[1] < f.months[0] || w[0] > f.months[1]) return false;
    }
    if (f.pMin > 0 && (t.p12 ?? 0) < f.pMin) return false;
    if (f.keepMax < 1 && t.keep != null && t.keep > f.keepMax) return false;
    if (skip !== "conf" && conf.size && !conf.has(t.conf ?? "none")) return false;
    if (skip !== "signals" && f.signals.length && !f.signals.every((s) => t.sk.includes(s))) return false;
    if (f.ewOnly && !t.ew) return false;
    if (f.pinOnly && !t.pin) return false;
    if (f.cadMax != null && (t.cad == null || t.cad > f.cadMax)) return false;
    if (f.valueMin > 0 && (t.v ?? 0) < f.valueMin) return false;
    if (f.shortlistOnly && !shortlist.has(t.id)) return false;
    if (skip !== "brush" && f.brush) {
      const x = t.p12 ?? 0;
      const y = openness(t);
      if (x < f.brush.x0 || x > f.brush.x1 || y < f.brush.y0 || y > f.brush.y1) return false;
    }
    if (q) {
      const hay = `${t.bn} ${t.c} ${t.g} ${t.inc ?? ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  };
}

export function activeFilterCount(f: Filters): number {
  let n = 0;
  if (f.lenses.length) n++;
  if (f.countries.length) n++;
  if (f.groups.length) n++;
  if (f.months) n++;
  if (f.pMin > 0) n++;
  if (f.keepMax < 1) n++;
  if (f.conf.length) n++;
  if (f.signals.length) n++;
  if (f.ewOnly) n++;
  if (f.pinOnly) n++;
  if (f.cadMax != null) n++;
  if (f.valueMin > 0) n++;
  if (f.shortlistOnly) n++;
  if (f.brush) n++;
  if (f.q) n++;
  return n;
}

// ---- formatting

export const pct = (x: number | null | undefined, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);

export function eur(v: number | null | undefined): string {
  if (v == null) return "–";
  if (v >= 1e9) return `€${(v / 1e9).toFixed(1)}B`;
  if (v >= 1e6) return `€${(v / 1e6).toFixed(v >= 1e7 ? 0 : 1)}M`;
  if (v >= 1e3) return `€${Math.round(v / 1e3)}k`;
  return `€${Math.round(v)}`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export function monthLabel(m: string | null, withYear = true): string {
  if (!m) return "–";
  const [y, mm] = m.split("-");
  return withYear ? `${MONTHS[+mm - 1]} ${y.slice(2)}` : MONTHS[+mm - 1];
}
export function windowLabel(t: Tender): string {
  if (!t.w0 || !t.w1) return "Any time in 2027";
  return `${monthLabel(t.w0)} – ${monthLabel(t.w1)}`;
}

export function addMonths(m: string, k: number): string {
  const [y, mm] = m.split("-").map(Number);
  const z = y * 12 + (mm - 1) + k;
  return `${Math.floor(z / 12)}-${String((z % 12) + 1).padStart(2, "0")}`;
}

export const tedUrl = (src: string) => (src.startsWith("http") ? src : `https://ted.europa.eu/en/notice/-/detail/${src}`);

export function toCSV(rows: Tender[], groupLabel: Map<string, string>, w: Weights): string {
  const head = ["priority", "buyer", "country", "cpv_group", "deal_type", "window_start", "window_end", "p_call_12m",
    "p_incumbent_keeps", "incumbent", "est_value_eur", "brief_confidence", "signals", "tender_id"];
  const esc = (x: unknown) => {
    const s = x == null ? "" : String(x);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = rows.map((t) =>
    [priority(t, w).toFixed(3), t.bn, t.c, `${t.g} ${groupLabel.get(t.g) ?? ""}`.trim(), t.dt, t.w0, t.w1, t.p12, t.keep, t.inc,
      t.v, t.conf, t.sig.join("; "), t.id].map(esc).join(","),
  );
  return [head.join(","), ...lines].join("\n");
}

export function download(name: string, text: string, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
