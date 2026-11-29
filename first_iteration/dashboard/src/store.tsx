import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Dataset, Lens } from "./data";
import { DEFAULT_WEIGHTS, EMPTY_FILTERS, type Filters, type Weights } from "./model";

export type View = "backtest" | "explore" | "map" | "graph" | "company" | "method";
export type Focus = { kind: "t" | "b" | "c"; i: number };

interface Store {
  ds: Dataset;
  view: View;
  setView: (v: View) => void;
  filters: Filters;
  setFilters: (f: Filters | ((f: Filters) => Filters)) => void;
  patch: (p: Partial<Filters>) => void;
  weights: Weights;
  setWeights: (w: Weights) => void;
  selected: number | null;
  select: (i: number | null) => void;
  company: number | null;
  setCompany: (i: number | null) => void;
  focus: Focus | null;
  openGraph: (f: Focus) => void;
  openCompany: (i: number) => void;
  shortlist: Set<string>;
  toggleShort: (id: string) => void;
  theme: "light" | "dark";
  setTheme: (t: "light" | "dark") => void;
  toast: (msg: string) => void;
  toastMsg: string | null;
}

const Ctx = createContext<Store | null>(null);
export const useStore = () => {
  const s = useContext(Ctx);
  if (!s) throw new Error("no store");
  return s;
};

const LS = {
  get<T>(k: string, d: T): T {
    try {
      const v = localStorage.getItem(k);
      return v == null ? d : (JSON.parse(v) as T);
    } catch {
      return d;
    }
  },
  set(k: string, v: unknown) {
    try {
      localStorage.setItem(k, JSON.stringify(v));
    } catch {
      /* private mode */
    }
  },
};

// ---- URL hash <-> state, so every view, lens, filter and selection can be linked
function parseHash() {
  const h = location.hash.replace(/^#\/?/, "");
  const [path, qs] = h.split("?");
  const p = new URLSearchParams(qs ?? "");
  const view = (["backtest", "explore", "map", "graph", "company", "method"].includes(path) ? path : "backtest") as View;
  const list = (k: string) => (p.get(k) ? p.get(k)!.split(",").filter(Boolean) : []);
  const num = (k: string) => (p.get(k) != null && p.get(k) !== "" ? Number(p.get(k)) : null);
  const f = p.get("f");
  let focus: Focus | null = null;
  if (f && /^[tbc]:\d+$/.test(f)) focus = { kind: f[0] as Focus["kind"], i: Number(f.slice(2)) };
  return {
    view,
    selected: num("t"),
    company: num("co"),
    focus,
    filters: {
      ...EMPTY_FILTERS,
      lenses: list("lens") as Lens[],
      countries: list("c"),
      groups: list("g"),
      signals: list("sig"),
      conf: list("conf"),
      pMin: num("p") ?? 0,
      keepMax: num("keep") ?? 1,
      cadMax: num("cad"),
      ewOnly: p.get("ew") === "1",
      pinOnly: p.get("pin") === "1",
      shortlistOnly: p.get("star") === "1",
      months: p.get("m") ? (p.get("m")!.split("_") as [string, string]) : null,
      q: p.get("q") ?? "",
    } as Filters,
  };
}

function buildHash(view: View, f: Filters, selected: number | null, company: number | null, focus: Focus | null) {
  const p = new URLSearchParams();
  if (view === "explore" || view === "map") {
    if (f.lenses.length) p.set("lens", f.lenses.join(","));
    if (f.countries.length) p.set("c", f.countries.join(","));
    if (f.groups.length) p.set("g", f.groups.join(","));
    if (f.signals.length) p.set("sig", f.signals.join(","));
    if (f.conf.length) p.set("conf", f.conf.join(","));
    if (f.pMin > 0) p.set("p", String(f.pMin));
    if (f.keepMax < 1) p.set("keep", String(f.keepMax));
    if (f.cadMax != null) p.set("cad", String(f.cadMax));
    if (f.ewOnly) p.set("ew", "1");
    if (f.pinOnly) p.set("pin", "1");
    if (f.shortlistOnly) p.set("star", "1");
    if (f.months) p.set("m", f.months.join("_"));
    if (f.q) p.set("q", f.q);
    if (selected != null) p.set("t", String(selected));
  }
  if (view === "company" && company != null) p.set("co", String(company));
  if (view === "graph" && focus) p.set("f", `${focus.kind}:${focus.i}`);
  const s = p.toString();
  return `#/${view}${s ? `?${s.replace(/%2C/g, ",").replace(/%3A/g, ":")}` : ""}`;
}

export function StoreProvider({ ds, children }: { ds: Dataset; children: ReactNode }) {
  const init = useRef(parseHash()).current;
  const [view, setViewRaw] = useState<View>(init.view);
  const [filters, setFilters] = useState<Filters>(init.filters);
  const [weights, setWeightsRaw] = useState<Weights>(() => LS.get("tf.weights", DEFAULT_WEIGHTS));
  const [selected, select] = useState<number | null>(init.selected);
  const [company, setCompany] = useState<number | null>(init.company);
  const [focus, setFocus] = useState<Focus | null>(init.focus);
  const [shortlist, setShortlist] = useState<Set<string>>(() => new Set(LS.get<string[]>("tf.shortlist", [])));
  const theme = "light" as const; // light only (viran.ai design system)
  const setThemeRaw = (_: "light" | "dark") => {};
  const [toastMsg, setToast] = useState<string | null>(null);
  const toastTimer = useRef<number>(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  // state -> hash (replace, so typing in filters doesn't flood history); view changes push
  const lastView = useRef(view);
  useEffect(() => {
    const h = buildHash(view, filters, selected, company, focus);
    if (h !== location.hash) {
      if (lastView.current !== view) history.pushState(null, "", h);
      else history.replaceState(null, "", h);
    }
    lastView.current = view;
  }, [view, filters, selected, company, focus]);

  // back/forward -> state
  useEffect(() => {
    const on = () => {
      const s = parseHash();
      lastView.current = s.view;
      setViewRaw(s.view);
      setFilters(s.filters);
      select(s.selected);
      setCompany(s.company);
      setFocus(s.focus);
    };
    addEventListener("popstate", on);
    return () => removeEventListener("popstate", on);
  }, []);

  const toast = useCallback((msg: string) => {
    setToast(msg);
    clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 3200);
  }, []);

  const value = useMemo<Store>(
    () => ({
      ds,
      view,
      setView: setViewRaw,
      filters,
      setFilters,
      patch: (p) => setFilters((f) => ({ ...f, ...p })),
      weights,
      setWeights: (w) => {
        setWeightsRaw(w);
        LS.set("tf.weights", w);
      },
      selected,
      select,
      company,
      setCompany,
      focus,
      openGraph: (f) => {
        setFocus(f);
        setViewRaw("graph");
      },
      openCompany: (i) => {
        setCompany(i);
        setViewRaw("company");
      },
      shortlist,
      toggleShort: (id) =>
        setShortlist((s) => {
          const n = new Set(s);
          if (n.has(id)) n.delete(id);
          else n.add(id);
          LS.set("tf.shortlist", [...n]);
          return n;
        }),
      theme,
      setTheme: (t) => setThemeRaw(t),
      toast,
      toastMsg,
    }),
    [ds, view, filters, weights, selected, company, focus, shortlist, theme, toast, toastMsg],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
