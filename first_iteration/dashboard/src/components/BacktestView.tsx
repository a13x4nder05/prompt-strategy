import { pct, tedUrl } from "../model";
import { useStore } from "../store";

function fmtMonths(v: number | null) {
  if (v == null) return "–";
  if (v < -0.2) {
    const abs = Math.abs(v);
    return `${abs.toFixed(abs >= 10 ? 0 : 1)} month${abs >= 1.5 ? "s" : ""} overdue`;
  }
  const abs = Math.abs(v);
  if (abs < 0.2) return "now";
  return `~${abs.toFixed(abs >= 10 ? 0 : 1)} month${abs >= 1.5 ? "s" : ""}`;
}

function fmtDate(iso: string) {
  return new Date(`${iso}T00:00:00`).toLocaleDateString("en-GB", { year: "numeric", month: "short", day: "numeric" });
}

function articleFor(s: string) {
  return /^[aeiou]/i.test(s.trim()) ? "An" : "A";
}

function predictedCallLabel(groupLabel: string) {
  const label = groupLabel.trim();
  if (!label) return "A medtech call";
  const cleaned = /^\d{4}\s+/.test(label) ? label.replace(/^\d{4}\s+/, "") : label;
  const plain = cleaned === cleaned.toLowerCase() ? cleaned : cleaned.toLowerCase();
  return `${articleFor(plain)} ${plain} call`;
}

function timingVerdict(days: number | null) {
  if (days == null) return "Pair hit verified";
  if (days <= 5) return "Timing matched very closely";
  if (days <= 14) return "Timing matched closely";
  if (days <= 31) return "Timing direction was right";
  return "Pair hit verified";
}

export default function BacktestView() {
  const { ds } = useStore();
  const bt = ds.meta.backtest2025;
  const rows = [
    {
      label: "AUC",
      model: bt.model.auc,
      baseline: bt.baseline.auc,
      delta: bt.model.auc != null && bt.baseline.auc != null ? bt.model.auc - bt.baseline.auc : null,
      fmt: (x: number | null) => (x == null ? "–" : x.toFixed(3)),
    },
    {
      label: "Average precision",
      model: bt.model.avgPrecision,
      baseline: bt.baseline.avgPrecision,
      delta: bt.model.avgPrecision != null && bt.baseline.avgPrecision != null ? bt.model.avgPrecision - bt.baseline.avgPrecision : null,
      fmt: (x: number | null) => (x == null ? "–" : x.toFixed(3)),
    },
    {
      label: "Top 1,000 precision",
      model: bt.topK.modelTop1000,
      baseline: bt.topK.baselineTop1000,
      delta: bt.topK.modelTop1000 != null && bt.topK.baselineTop1000 != null ? bt.topK.modelTop1000 - bt.topK.baselineTop1000 : null,
      fmt: (x: number | null) => pct(x, 1),
    },
    {
      label: "Quiet top 1,000 precision",
      model: bt.topK.quietModelTop1000,
      baseline: bt.topK.quietBaselineTop1000,
      delta: bt.topK.quietModelTop1000 != null && bt.topK.quietBaselineTop1000 != null ? bt.topK.quietModelTop1000 - bt.topK.quietBaselineTop1000 : null,
      fmt: (x: number | null) => pct(x, 1),
    },
  ];

  return (
    <div className="page">
      <div className="page-inner">
        <div>
          <h2 className="h">2025 backtest</h2>
          <p className="lede">
            Frozen on {bt.snapshot}. We asked one simple question: which buyer × product-group pairs would publish at least one call in 2025?
          </p>
        </div>

        <div className="backtest-summary">
          <div className="backtest-summary-card">
            <div className="k">What is scored</div>
            <div className="v">Buyer × 4-digit CPV group</div>
            <div className="d">Not exact tender titles.</div>
          </div>
          <div className="backtest-summary-card">
            <div className="k">What counts as a hit</div>
            <div className="v">At least one real 2025 call</div>
            <div className="d">In that buyer × group pair.</div>
          </div>
          <div className="backtest-summary-card">
            <div className="k">Simple baseline</div>
            <div className="v">Repeat the frequent buyers</div>
            <div className="d">Rank by 3-year buying frequency and recency.</div>
          </div>
        </div>

        <section className="panel" style={{ padding: "4px 16px 16px" }}>
          <div className="section-title">Model vs simple baseline</div>
          <p className="helper" style={{ marginTop: 0, marginBottom: 10 }}>
            Higher is better. The baseline just repeats buyers who bought this group most often in the previous 3 years.
          </p>
          <div className="backtest-score-table" role="table" aria-label="Backtest metrics">
            <div className="backtest-score-head" role="row">
              <div role="columnheader">Metric</div>
              <div role="columnheader">Model</div>
              <div role="columnheader">Baseline</div>
              <div role="columnheader">Lift</div>
            </div>
            {rows.map((r) => {
              const d = r.delta ?? 0;
              return (
                <div key={r.label} className="backtest-score-row" role="row">
                  <div role="cell">
                    <div className="backtest-score-label">{r.label}</div>
                    <div className="backtest-score-note">
                      {r.label === "Quiet top 1,000 precision" ? `Quiet pairs only · base rate ${pct(bt.quietModel.baseRate, 1)}` : `Base rate ${pct(bt.model.baseRate, 1)}`}
                    </div>
                  </div>
                  <div role="cell" className="num backtest-score-value">{r.fmt(r.model)}</div>
                  <div role="cell" className="num muted backtest-score-value">{r.fmt(r.baseline)}</div>
                  <div role="cell" className={`backtest-score-lift ${d > 0.005 ? "up" : d < -0.005 ? "down" : ""}`}>
                    {d > 0 ? "+" : ""}
                    {r.label.includes("precision") ? `${(d * 100).toFixed(1)} pt` : d.toFixed(3)}
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="panel" style={{ padding: "4px 16px 16px" }}>
          <div className="section-title">Three proof points</div>
          <p className="helper" style={{ marginTop: 0, marginBottom: 10 }}>
            These are pair-level hits: right buyer, right product family, and in two cases very close timing.
          </p>
          <div className="proof-grid">
            {bt.examples.map((ex) => (
              <article key={`${ex.buyer}-${ex.group}`} className="proof-card">
                <div className="proof-head">
                  <div>
                    <div className="proof-title">{ex.buyer}</div>
                    <div className="proof-sub">
                      {ex.country} · {ex.group} {ex.groupLabel}
                    </div>
                  </div>
                  {ex.quiet && <span className="proof-chip quiet">Quiet pair</span>}
                </div>
                <div className="proof-chips" aria-label="Presentation summary">
                  <span className="proof-chip hit">Right buyer × group</span>
                  <span className="proof-chip success">{timingVerdict(ex.dueGapDays)}</span>
                </div>
                <div className="proof-stats">
                  <span>Score <strong className="mono">{ex.score.toFixed(3)}</strong></span>
                  <span>Predicted due {fmtMonths(ex.dueInMonths)}</span>
                  <span>Published in {ex.daysToActual} days</span>
                </div>
                <div className="proof-compare">
                  <section className="proof-pane predicted" aria-label="Prediction">
                    <div className="proof-pane-kicker">Prediction</div>
                    <div className="proof-pane-title">{predictedCallLabel(ex.groupLabel)}</div>
                    <ul className="proof-points compact">
                      <li><strong>{ex.group}</strong> {ex.groupLabel}</li>
                      <li>Expected timing: {fmtMonths(ex.dueInMonths)}</li>
                      <li>Confidence: <strong className="mono">{ex.score.toFixed(3)}</strong></li>
                    </ul>
                  </section>
                  <section className="proof-pane actual" aria-label="Actual notice">
                    <div className="proof-pane-kicker">Actual 2025 notice</div>
                    <div className="proof-pane-title">{ex.actualTitle}</div>
                    <div className="proof-sub">{fmtDate(ex.actualDate)} · {ex.actualPubno}</div>
                    <ul className="proof-points compact">
                      <li>Published {ex.daysToActual} days after the snapshot.</li>
                      {ex.dueGapDays != null && <li>Timing gap: {ex.dueGapDays} days.</li>}
                      <li>Verified TED call in the same buyer × group pair.</li>
                    </ul>
                  </section>
                </div>
                <a className="link-btn" href={tedUrl(ex.actualPubno)} target="_blank" rel="noreferrer" style={{ padding: 0 }}>
                  Open the published TED notice →
                </a>
              </article>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
