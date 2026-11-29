// Data model and loaders for the JSON written by `python run.py dashboard_data`.

export type Lens = "open_renewal" | "new_field" | "new_buyer" | "watch";
export const LENSES: Lens[] = ["open_renewal", "new_field", "new_buyer", "watch"];

export type Ranked = [string, number | null];

export interface Tender {
  i: number;
  id: string;
  bi: number; // buyer index (graph shard b<bi>.json)
  bn: string; // buyer name
  c: string; // country
  n2: string | null;
  lat: number | null; // buyer's NUTS 3 region centre (else NUTS 2, else country)
  lon: number | null;
  geoP: number | null; // 3, 2 or 0 (country)
  region: string | null;
  g: string; // 4-digit CPV group or "any"
  dt: string; // deal type as the pipeline names it
  lens: Lens[];
  pre: boolean; // not yet in medtech
  stage: string;
  w0: string | null;
  w1: string | null;
  p6: number | null;
  p12: number | null;
  score: number | null;
  keep: number | null;
  pNew: number | null;
  sbr: number | null;
  ew: boolean | null;
  inc: string | null;
  sig: string[];
  sk: string[];
  nEv: number;
  ctx: string | null;
  bid: Ranked[];
  win: Ranked[];
  cad: number | null;
  last: string | null;
  bN: number;
  conf: string | null;
  v: number | null;
  vLo: number | null;
  vHi: number | null;
  amt: string | null;
  pin: string | null;
  req: string | null;
  proc: string | null;
  award: string | null;
}

export interface Company {
  i: number;
  name: string;
  key: string | null;
  eudamed: boolean;
  home: string | null;
}

export interface Feed {
  companies: Company[];
  c: Int32Array;
  t: Int32Array;
  own: boolean[];
  rel: (number | null)[];
  ev: (number | null)[];
  sup: (boolean | null)[];
  byCompany: Map<number, number[]>; // company -> feed row indices
  byTender: Map<number, number[]>; // tender -> feed row indices
  companyByName: Map<string, number>;
}

export interface BacktestRow {
  subset: string;
  field: string;
  label: string;
  brief: number | null;
  baseline: number | null;
  n: number | null;
}

export interface SnapshotMetricBlock {
  rows: number;
  positives: number;
  baseRate: number | null;
  auc: number | null;
  avgPrecision: number | null;
}

export interface Backtest2025Example {
  buyer: string;
  country: string;
  group: string;
  groupLabel: string;
  quiet: boolean;
  score: number;
  calls3y: number | null;
  monthsSinceCall: number | null;
  dueInMonths: number | null;
  actualDate: string;
  actualPubno: string;
  actualTitle: string;
  daysToActual: number;
  dueGapDays: number | null;
  reasons?: string[];
}

export interface Backtest2025 {
  snapshot: string;
  targetWindow: [string, string];
  verifiedAgainst: string;
  model: SnapshotMetricBlock;
  baseline: SnapshotMetricBlock;
  quietModel: SnapshotMetricBlock;
  quietBaseline: SnapshotMetricBlock;
  topK: {
    modelTop100: number | null;
    modelTop1000: number | null;
    baselineTop1000: number | null;
    quietModelTop1000: number | null;
    quietBaselineTop1000: number | null;
  };
  examples: Backtest2025Example[];
}

export interface Meta {
  cutoff: string;
  counts: {
    tenders: number;
    buyers: number;
    companies: number;
    feedRows: number;
    nodes: Record<string, number>;
    edges: Record<string, number>;
    briefs: { n: number; confidence: Record<string, number>; with_pin: number; with_buyer_documents: number };
  };
  lens: Record<Lens, number>;
  dealTypes: Record<string, number>;
  groups: [string, string][];
  signalKinds: Record<string, number>;
  traceability: Record<string, number>;
  backtest: BacktestRow[];
  backtest2025: Backtest2025;
  backtestWindow: [string, string];
  models: {
    newCategory: Record<string, number>;
    newCategoryBaseline: Record<string, number>;
    newBuyers: Record<string, number>;
    thresholds: Record<string, number>;
  };
  shards: { n: number; maxMB: number; totalMB: number };
}

export interface Dataset {
  meta: Meta;
  tenders: Tender[];
  feed: Feed;
  groupLabel: Map<string, string>;
}

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(`${import.meta.env.BASE_URL}data/${path}`);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

export async function loadDataset(): Promise<Dataset> {
  const [meta, cols, feedRaw] = await Promise.all([
    getJSON<Meta>("meta.json"),
    getJSON<Record<string, unknown[]>>("tenders.json"),
    getJSON<Record<string, unknown>>("feed.json"),
  ]);
  const n = (cols.id as string[]).length;
  const keys = Object.keys(cols);
  const tenders: Tender[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const o: Record<string, unknown> = { i };
    for (const k of keys) o[k] = cols[k][i];
    tenders[i] = o as unknown as Tender;
  }
  const comps = (feedRaw.companies as [string, string | null, boolean, string | null][]).map(
    ([name, key, eudamed, home], i) => ({ i, name, key, eudamed, home }),
  );
  const c = Int32Array.from(feedRaw.c as number[]);
  const t = Int32Array.from(feedRaw.t as number[]);
  const byCompany = new Map<number, number[]>();
  const byTender = new Map<number, number[]>();
  for (let r = 0; r < c.length; r++) {
    (byCompany.get(c[r]) ?? byCompany.set(c[r], []).get(c[r])!).push(r);
    (byTender.get(t[r]) ?? byTender.set(t[r], []).get(t[r])!).push(r);
  }
  const feed: Feed = {
    companies: comps,
    c,
    t,
    own: feedRaw.own as boolean[],
    rel: feedRaw.rel as (number | null)[],
    ev: feedRaw.ev as (number | null)[],
    sup: feedRaw.sup as (boolean | null)[],
    byCompany,
    byTender,
    companyByName: new Map(comps.map((x) => [x.name, x.i])),
  };
  return { meta, tenders, feed, groupLabel: new Map(meta.groups) };
}

// ---- graph shards (one per buyer)

export type NodeLabel =
  | "PredictedTender"
  | "Buyer"
  | "Company"
  | "Signal"
  | "Notice"
  | "Context"
  | "CPV"
  | "Region"
  | "Amount";

export interface GNode {
  id: string;
  label: NodeLabel;
  name: string;
  a: Record<string, unknown>;
}
export interface GEdge {
  s: string;
  type: string;
  d: string;
  a: Record<string, unknown> | null;
}
export interface BriefLine {
  f: string;
  t: string;
  lv: string | null;
  ex: string | null;
  src: string[];
}
export interface Shard {
  nodes: GNode[];
  edges: GEdge[];
  briefs: Record<string, BriefLine[]>;
}

const shardCache = new Map<number, Promise<Shard>>();

export function loadShard(bi: number): Promise<Shard> {
  let p = shardCache.get(bi);
  if (!p) {
    p = getJSON<{ nodes: [string, NodeLabel, string, Record<string, unknown>?][]; edges: [number, string, number, Record<string, unknown>?][]; briefs: Record<string, BriefLine[]> }>(
      `graph/b${bi}.json`,
    ).then((raw) => {
      const nodes = raw.nodes.map(([id, label, name, a]) => ({ id, label, name, a: a ?? {} }));
      const edges = raw.edges.map(([s, type, d, a]) => ({ s: nodes[s].id, type, d: nodes[d].id, a: a ?? null }));
      return { nodes, edges, briefs: raw.briefs };
    });
    p.catch(() => shardCache.delete(bi));
    shardCache.set(bi, p);
  }
  return p;
}
