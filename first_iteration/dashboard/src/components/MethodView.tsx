import { useMemo, useState, type CSSProperties } from "react";
import { useStore } from "../store";
import { LENS_META, pct } from "../model";
import { LENSES } from "../data";
import { LensIcon } from "./ui";

const SUBSETS: [string, string][] = [
  ["buyer has calls in group", "Buyer has called in the group before"],
  ["no own calls in group", "No earlier call in the group"],
  ["all", "All test calls"],
];

export default function MethodView() {
  const { ds, patch, setView } = useStore();
  const m = ds.meta;
  const [subset, setSubset] = useState(SUBSETS[0][0]);
  const rows = useMemo(() => m.backtest.filter((r) => r.subset === subset && r.brief != null && r.baseline != null).sort((a, b) => (b.brief! - b.baseline!) - (a.brief! - a.baseline!)), [m, subset]);
  const wins = rows.filter((r) => r.brief! > r.baseline! + 0.005).length;
  const nc = m.models.newCategory;
  const ncb = m.models.newCategoryBaseline;
  const nb = m.models.newBuyers;

  return (
    <div className="page">
      <div className="page-inner">
        <div>
          <h2 className="h">Method &amp; accuracy</h2>
          <p className="lede">
            What each deal type means, how the predictions were checked, and how often the drafted call brief matched the call that was
            later published. Cutoff {m.cutoff}; nothing after it was used.
          </p>
        </div>

        <div className="stat-row">
          <div className="stat">
            <div className="k">Predicted tenders</div>
            <div className="v">{m.counts.tenders.toLocaleString("en")}</div>
            <div className="d">{m.counts.buyers.toLocaleString("en")} buyers</div>
          </div>
          <div className="stat">
            <div className="k">Knowledge graph</div>
            <div className="v">{Object.values(m.counts.nodes).reduce((a, b) => a + b, 0).toLocaleString("en")}</div>
            <div className="d">nodes · {Object.values(m.counts.edges).reduce((a, b) => a + b, 0).toLocaleString("en")} edges</div>
          </div>
          <div className="stat">
            <div className="k">Traceable</div>
            <div className="v">{pct(m.traceability.actionable_tenders_with_an_evidence_url, 2)}</div>
            <div className="d">of deals link to the notice behind a signal</div>
          </div>
          <div className="stat">
            <div className="k">Call briefs</div>
            <div className="v">{m.counts.briefs.n.toLocaleString("en")}</div>
            <div className="d">
              {pct(m.counts.briefs.confidence.high / m.counts.briefs.n)} high confidence · {pct(m.counts.briefs.with_pin)} with a PIN
            </div>
          </div>
          <div className="stat">
            <div className="k">Company feed</div>
            <div className="v">{m.counts.feedRows.toLocaleString("en")}</div>
            <div className="d">rows for {m.counts.companies.toLocaleString("en")} companies</div>
          </div>
        </div>

        <section className="panel" style={{ padding: "4px 16px 16px" }}>
          <div className="section-title">The four deal types</div>
          <dl className="def-list" style={{ margin: 0, display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "4px 24px" }}>
            {LENSES.map((l) => (
              <div key={l} style={{ "--lens": LENS_META[l].color } as CSSProperties}>
                <dt>
                  <span style={{ color: "var(--lens)" }}>
                    <LensIcon lens={l} size={15} />
                  </span>
                  {LENS_META[l].label}{" "}
                  <span className="num muted" style={{ fontWeight: 400 }}>
                    {m.lens[l]?.toLocaleString("en")}
                  </span>
                </dt>
                <dd>{LENS_META[l].blurb}</dd>
                <dd>
                  <button
                    className="link-btn"
                    style={{ padding: 0 }}
                    onClick={() => {
                      patch({ lenses: [l] });
                      setView("explore");
                    }}
                  >
                    Show these calls →
                  </button>
                </dd>
              </div>
            ))}
          </dl>
          <p className="helper" style={{ marginTop: 12 }}>
            Thresholds: an open renewal needs the incumbent to keep with p ≤ {m.models.thresholds.type1_keep_max}; a new category or new buyer needs a call
            chance ≥ {m.models.thresholds.type2_p_min}. Some calls are both an open renewal and a new buyer (a renamed buyer).
          </p>
        </section>

        <div className="cols-3">
          <section className="stat">
            <div className="k">New category model (deal type 2)</div>
            <div className="v">{nc.auc?.toFixed(2)}</div>
            <div className="d">
              AUC, against {ncb.auc?.toFixed(2)} for country popularity. Precision in the top 500 per quarter {pct(nc.precision_top500_per_quarter)} against{" "}
              {pct(ncb.precision_top500_per_quarter, 1)}.
            </div>
          </section>
          <section className="stat">
            <div className="k">New buyers (deal type 3)</div>
            <div className="v">{nb.auc?.toFixed(2)}</div>
            <div className="d">
              AUC of the call model on buyers new to medtech; {pct(nb.precision_top100_per_quarter)} of the top 100 per quarter called.
            </div>
          </section>
          <section className="stat">
            <div className="k">Brief backtest</div>
            <div className="v">
              {wins} / {rows.length}
            </div>
            <div className="d">fields where the brief beats the country × group baseline ({SUBSETS.find((s) => s[0] === subset)?.[1].toLowerCase()})</div>
          </section>
        </div>

        <section className="panel" style={{ padding: "4px 16px 16px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <div className="section-title" style={{ marginBottom: 8 }}>
              Call brief against the obvious prior, on calls published {m.backtestWindow[0]} – {m.backtestWindow[1]}
            </div>
            <div className="chips" role="radiogroup" aria-label="Backtest subset" style={{ marginLeft: "auto" }}>
              {SUBSETS.map(([k, l]) => (
                <button key={k} className="chip" role="radio" aria-checked={subset === k} aria-pressed={subset === k} onClick={() => setSubset(k)}>
                  {l}
                </button>
              ))}
            </div>
          </div>
          <div className="legend" style={{ marginBottom: 6 }}>
            <span>
              <i className="sw" style={{ background: "var(--primary)", borderRadius: 2 }} />
              Brief (drafted from data 6+ months before)
            </span>
            <span>
              <i className="sw" style={{ background: "var(--border-strong)", borderRadius: 2 }} />
              Country × group baseline
            </span>
          </div>
          {rows.map((r) => {
            const d = r.brief! - r.baseline!;
            const scale = r.field === "text" ? 0.4 : 1;
            return (
              <div key={r.field} className="bt-row">
                <div>
                  <div style={{ fontWeight: 500 }}>{r.label}</div>
                  <div className="muted" style={{ fontSize: 13 }}>
                    n = {r.n?.toLocaleString("en")}
                    {r.field === "text" || r.field === "sel_types" ? " · similarity score" : ""}
                  </div>
                </div>
                <div className="bt-bars" aria-label={`${r.label}: brief ${r.brief!.toFixed(2)}, baseline ${r.baseline!.toFixed(2)}`}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <div className="bt-bar" style={{ width: `${(r.brief! / scale) * 80}%`, background: "var(--primary)" }} />
                    <span className="num" style={{ fontSize: 13 }}>
                      {r.field === "text" || r.field === "sel_types" ? r.brief!.toFixed(2) : pct(r.brief)}
                    </span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <div className="bt-bar" style={{ width: `${(r.baseline! / scale) * 80}%`, background: "var(--border-strong)" }} />
                    <span className="num muted" style={{ fontSize: 13 }}>
                      {r.field === "text" || r.field === "sel_types" ? r.baseline!.toFixed(2) : pct(r.baseline)}
                    </span>
                  </div>
                </div>
                <div className={`bt-delta ${d > 0.005 ? "up" : d < -0.005 ? "down" : ""}`}>
                  {d > 0 ? "+" : ""}
                  {r.field === "text" || r.field === "sel_types" ? d.toFixed(2) : `${(d * 100).toFixed(0)} pt`}
                </div>
              </div>
            );
          })}
          <p className="helper" style={{ marginTop: 10 }}>
            Where the buyer has called in the group before, the brief is built from its own calls and beats the prior on most fields; where it has not
            (most new categories and new buyers), the brief is the country template and ties with the baseline.
          </p>
        </section>

        <section className="panel" style={{ padding: "4px 16px 16px" }}>
          <div className="section-title">Caveats</div>
          <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-2)", display: "grid", gap: 4 }}>
            <li>Call content exists only in eForms (from Nov 2023), so a buyer whose last call predates it gets a country template.</li>
            <li>Estimated values stay hard: within a factor of 2 only about 4 times in 10. Many stated values are framework ceilings.</li>
            <li>Quality-criterion names are free text in the buyer's language, so their match rate is a lower bound.</li>
            <li>Supplier keys are matched across countries, so a competitor list can show a sister company from another country.</li>
            <li>OpenTender data (CC BY-NC-SA) reaches the graph through buyer purchase history and the step 3 and 4 inputs.</li>
          </ul>
        </section>
      </div>
    </div>
  );
}
