import { useMemo, useState, type CSSProperties } from "react";
import { DownloadSimple, Factory, Graph, MagnifyingGlass, ShieldWarning, Sword, CheckCircle } from "@phosphor-icons/react";
import type { Lens } from "../data";
import { LENSES } from "../data";
import { download, eur, LENS_META, pct, windowLabel } from "../model";
import { useStore } from "../store";
import { LensBadge, LensIcon, Meter } from "./ui";
import { countryName } from "./FilterRail";

export default function CompanyView() {
  const { company } = useStore();
  return (
    <div className="page">
      <div className="page-inner">{company == null ? <Picker /> : <Company ci={company} key={company} />}</div>
    </div>
  );
}

function Picker() {
  const { ds, setCompany } = useStore();
  const [q, setQ] = useState("");
  const top = useMemo(() => {
    const s = q.trim().toLowerCase();
    const scored = ds.feed.companies
      .filter((c) => !s || c.name.toLowerCase().includes(s))
      .map((c) => {
        const rows = ds.feed.byCompany.get(c.i) ?? [];
        let ev = 0;
        let own = 0;
        for (const r of rows) {
          if (ds.feed.own[r]) own++;
          else ev += ds.feed.ev[r] ?? 0;
        }
        return { c, n: rows.length, ev, own };
      })
      .sort((a, b) => b.ev - a.ev);
    return scored.slice(0, 24);
  }, [ds, q]);
  return (
    <>
      <div>
        <h2 className="h">Company view</h2>
        <p className="lede">
          Pick a supplier to see its 2027 feed the way it would: the renewals it has to defend, the calls where it fits best, and the
          competitors it keeps meeting. {ds.feed.companies.length.toLocaleString("en")} companies have a feed.
        </p>
      </div>
      <div className="search" style={{ width: "min(520px, 100%)" }}>
        <MagnifyingGlass size={16} aria-hidden />
        <input autoFocus placeholder="Find a company, e.g. Siemens, Medtronic, Getinge" aria-label="Find a company" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>
      <div className="section-title" style={{ marginBottom: 0 }}>
        {q ? "Matches" : "Largest expected 2027 pipelines"}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: 10 }}>
        {top.map(({ c, n, ev, own }) => (
          <button key={c.i} className="stat" style={{ textAlign: "left", cursor: "pointer" }} onClick={() => setCompany(c.i)}>
            <div style={{ fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={c.name}>
              {c.name}
            </div>
            <div className="d">
              {c.home ? `${countryName(c.home)} · ` : ""}
              {n} tenders · {own} own renewals · Σ expected wins <span className="num">{ev.toFixed(2)}</span>
            </div>
          </button>
        ))}
        {!top.length && <p className="muted">No company matches “{q}”.</p>}
      </div>
    </>
  );
}

function Company({ ci }: { ci: number }) {
  const { ds, setCompany, select, setView, openGraph, openCompany, toast } = useStore();
  const c = ds.feed.companies[ci];
  const [lensF, setLensF] = useState<Lens | null>(null);
  const data = useMemo(() => {
    const rows = ds.feed.byCompany.get(ci) ?? [];
    const own = rows.filter((r) => ds.feed.own[r]).map((r) => ds.tenders[ds.feed.t[r]]).sort((a, b) => (a.keep ?? 1) - (b.keep ?? 1));
    const opp = rows
      .filter((r) => !ds.feed.own[r])
      .map((r) => ({ t: ds.tenders[ds.feed.t[r]], rel: ds.feed.rel[r] ?? 0, ev: ds.feed.ev[r] ?? 0, sup: ds.feed.sup[r] }))
      .sort((a, b) => b.ev - a.ev);
    const lens = new Map<Lens, number>();
    for (const o of opp) for (const l of o.t.lens) lens.set(l, (lens.get(l) ?? 0) + 1);
    const comp = new Map<string, number>();
    for (const o of [...opp.map((x) => x.t), ...own]) {
      for (const [n] of [...o.win, ...o.bid].slice(0, 8)) if (n !== c.name) comp.set(n, (comp.get(n) ?? 0) + 1);
    }
    const countries = new Map<string, number>();
    for (const r of rows) {
      const cc = ds.tenders[ds.feed.t[r]].c;
      countries.set(cc, (countries.get(cc) ?? 0) + 1);
    }
    const ev = opp.reduce((s, o) => s + o.ev, 0);
    return {
      own,
      opp,
      lens,
      ev,
      atRisk: own.filter((t) => (t.keep ?? 1) < 0.5).length,
      comp: [...comp.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10),
      countries: [...countries.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8),
    };
  }, [ds, ci, c.name]);
  const opp = lensF ? data.opp.filter((o) => o.t.lens.includes(lensF)) : data.opp;
  const maxRel = Math.max(1e-9, ...data.opp.map((o) => o.rel));
  const open = (i: number) => {
    select(i);
    setView("explore");
  };
  const exportFeed = () => {
    const head = "role,buyer,country,cpv_group,deal_type,window,p_call_12m,p_incumbent_keeps,relevance,expected_value,incumbent";
    const esc = (x: unknown) => (x == null ? "" : /[",\n]/.test(String(x)) ? `"${String(x).replace(/"/g, '""')}"` : String(x));
    const lines = [
      ...data.own.map((t) => ["own renewal", t.bn, t.c, t.g, t.dt, windowLabel(t), t.p12, t.keep, "", "", t.inc].map(esc).join(",")),
      ...data.opp.map((o) => ["opportunity", o.t.bn, o.t.c, o.t.g, o.t.dt, windowLabel(o.t), o.t.p12, o.t.keep, o.rel, o.ev, o.t.inc].map(esc).join(",")),
    ];
    download(`feed-2027-${c.name.replace(/[^\w]+/g, "-").slice(0, 40)}.csv`, [head, ...lines].join("\n"));
    toast(`Exported ${lines.length} rows`);
  };
  const maxComp = Math.max(1, ...data.comp.map(([, n]) => n));
  const maxC = Math.max(1, ...data.countries.map(([, n]) => n));

  return (
    <>
      <div style={{ display: "flex", alignItems: "flex-start", gap: 12, flexWrap: "wrap" }}>
        <div style={{ flex: 1, minWidth: 260 }}>
          <button className="link-btn" style={{ padding: 0 }} onClick={() => setCompany(null)}>
            ← All companies
          </button>
          <h2 className="h" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Factory size={22} aria-hidden /> {c.name}
          </h2>
          <p className="lede">
            {c.home ? `Most of its feed is in ${countryName(c.home)}. ` : ""}
            {c.eudamed ? (
              <span>
                <CheckCircle size={13} weight="fill" style={{ color: "var(--ok)", verticalAlign: -2 }} aria-hidden /> Registered in EUDAMED.
              </span>
            ) : (
              "Not found in EUDAMED (may be a distributor)."
            )}
          </p>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button className="btn" onClick={() => openGraph({ kind: "c", i: ci })}>
            <Graph size={14} aria-hidden /> Show in graph
          </button>
          <button className="btn" onClick={exportFeed}>
            <DownloadSimple size={14} aria-hidden /> Export feed
          </button>
        </div>
      </div>

      <div className="stat-row">
        <div className="stat">
          <div className="k">Opportunities in its feed</div>
          <div className="v">{data.opp.length.toLocaleString("en")}</div>
          <div className="d">calls it fits but does not hold</div>
        </div>
        <div className="stat">
          <div className="k">Own renewals</div>
          <div className="v">{data.own.length}</div>
          <div className="d">{data.atRisk} at risk (incumbent keeps &lt; 50%)</div>
        </div>
        <div className="stat">
          <div className="k">Expected wins</div>
          <div className="v">{data.ev.toFixed(2)}</div>
          <div className="d">Σ chance of a call × fit, over opportunities</div>
        </div>
        <div className="stat">
          <div className="k">Countries</div>
          <div className="v">{data.countries.length}</div>
          <div className="d">{data.countries.slice(0, 3).map(([cc]) => cc).join(", ")}</div>
        </div>
      </div>

      <div className="cols-2">
        <section className="panel">
          <div className="panel-head">
            <ShieldWarning size={16} style={{ color: "var(--danger)" }} aria-hidden />
            <h2>Defend: its renewals, most at risk first</h2>
          </div>
          <div className="list" style={{ marginTop: 6 }}>
            <div className="list-row head">
              <span>Buyer and group</span>
              <span>Chance of call</span>
              <span>It keeps the contract</span>
              <span>Window</span>
            </div>
            {data.own.length === 0 && <p className="helper" style={{ padding: "8px 12px" }}>It is not the incumbent of any predicted call.</p>}
            {data.own.slice(0, 40).map((t) => (
              <button key={t.i} className="list-row" onClick={() => open(t.i)}>
                <span style={{ minWidth: 0 }}>
                  <div style={{ fontWeight: 500, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{t.bn}</div>
                  <div className="muted" style={{ fontSize: 13 }}>
                    {t.c} · {t.g} {ds.groupLabel.get(t.g)}
                  </div>
                </span>
                <Meter v={t.p12} />
                <Meter v={t.keep} color={(t.keep ?? 1) < 0.5 ? "var(--danger)" : "var(--ok)"} />
                <span style={{ fontSize: 13.5 }}>{windowLabel(t)}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <Sword size={16} style={{ color: "var(--primary)" }} aria-hidden />
            <h2>Attack: best opportunities</h2>
            <div className="right chips">
              <button className="chip" aria-pressed={lensF == null} onClick={() => setLensF(null)}>
                All <span className="count">{data.opp.length}</span>
              </button>
              {LENSES.filter((l) => data.lens.get(l)).map((l) => (
                <button key={l} className="chip" aria-pressed={lensF === l} onClick={() => setLensF(lensF === l ? null : l)} style={{ "--lens": LENS_META[l].color } as CSSProperties}>
                  <LensIcon lens={l} size={11} /> <span className="count">{data.lens.get(l)}</span>
                  <span className="sr-only">{LENS_META[l].label}</span>
                </button>
              ))}
            </div>
          </div>
          <div className="list" style={{ marginTop: 6 }}>
            <div className="list-row head">
              <span>Buyer and group</span>
              <span>Chance of call</span>
              <span>Fit</span>
              <span>Value</span>
            </div>
            {opp.slice(0, 40).map((o) => (
              <button key={o.t.i} className="list-row" onClick={() => open(o.t.i)}>
                <span style={{ minWidth: 0 }}>
                  <div style={{ fontWeight: 500, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{o.t.bn}</div>
                  <div className="muted" style={{ fontSize: 13, display: "flex", gap: 6, alignItems: "center", overflow: "hidden" }}>
                    <LensBadge lens={o.t.lens[0]} pre={o.t.pre} />
                    <span style={{ whiteSpace: "nowrap" }}>
                      {o.t.c} · {o.t.g}
                      {o.sup ? " · already supplies this buyer" : ""}
                    </span>
                  </div>
                </span>
                <Meter v={o.t.p12} />
                <Meter v={o.rel / maxRel} color="var(--node-company)" label="Fit" text={pct(o.rel, 1)} />
                <span className="num" style={{ fontSize: 13.5 }}>
                  {eur(o.t.v)}
                </span>
              </button>
            ))}
          </div>
        </section>
      </div>

      <div className="cols-2">
        <section className="panel" style={{ padding: "0 0 10px" }}>
          <div className="panel-head">
            <h2>Competitors it meets most</h2>
          </div>
          <p className="helper" style={{ margin: "2px 12px 8px" }}>
            How often each company is among the likely winners or bidders of the same calls.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: 3, padding: "0 12px" }}>
            {data.comp.map(([n, k]) => {
              const ci2 = ds.feed.companyByName.get(n);
              return (
                <div key={n} style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) 1fr 36px", gap: 10, alignItems: "center", fontSize: 14.5 }}>
                  {ci2 != null ? (
                    <button className="link-btn" style={{ textAlign: "left", color: "var(--text)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", padding: 0 }} onClick={() => openCompany(ci2)}>
                      {n}
                    </button>
                  ) : (
                    <span>{n}</span>
                  )}
                  <span style={{ height: 8, borderRadius: 3, background: "var(--node-company)", width: `${(k / maxComp) * 100}%`, opacity: 0.8 }} />
                  <span className="num muted" style={{ fontSize: 13.5, textAlign: "right" }}>
                    {k}
                  </span>
                </div>
              );
            })}
          </div>
        </section>
        <section className="panel" style={{ padding: "0 0 10px" }}>
          <div className="panel-head">
            <h2>Where its feed is</h2>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 3, padding: "8px 12px 0" }}>
            {data.countries.map(([cc, k]) => (
              <div key={cc} style={{ display: "grid", gridTemplateColumns: "140px 1fr 40px", gap: 10, alignItems: "center", fontSize: 14.5 }}>
                <span>{countryName(cc)}</span>
                <span style={{ height: 8, borderRadius: 3, background: "var(--primary)", width: `${(k / maxC) * 100}%`, opacity: 0.8 }} />
                <span className="num muted" style={{ fontSize: 13.5, textAlign: "right" }}>
                  {k}
                </span>
              </div>
            ))}
          </div>
        </section>
      </div>
    </>
  );
}
