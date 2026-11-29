import { useEffect, useState } from "react";
import { loadDataset, type Dataset } from "./data";
import { StoreProvider, useStore } from "./store";
import TopBar from "./components/TopBar";
import ExploreView from "./components/ExploreView";
import GraphPage from "./components/GraphPage";
import MapView from "./components/MapView";
import CompanyView from "./components/CompanyView";
import MethodView from "./components/MethodView";
import BacktestView from "./components/BacktestView";

export default function App() {
  const [ds, setDs] = useState<Dataset | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    setErr(null);
    loadDataset().then(setDs, (e: Error) => setErr(e.message));
  }, [attempt]);

  if (err)
    return (
      <div className="empty" style={{ height: "100dvh" }} role="alert">
        <h1 style={{ margin: 0, fontSize: 18, color: "var(--text)" }}>The dashboard data could not be loaded</h1>
        <p style={{ margin: 0, maxWidth: "60ch" }}>
          {err}. Generate it from <code>first_iteration/</code> with <code className="mono">python run.py dashboard_data</code>, then retry.
        </p>
        <button className="btn primary" onClick={() => setAttempt((a) => a + 1)}>
          Retry
        </button>
      </div>
    );
  if (!ds)
    return (
      <div className="loading" style={{ position: "fixed" }} aria-live="polite">
        <div className="spinner" />
        <span>Loading 9,838 predicted tenders…</span>
      </div>
    );
  return (
    <StoreProvider ds={ds}>
      <Shell />
    </StoreProvider>
  );
}

function Shell() {
  const { view, toastMsg } = useStore();
  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <TopBar />
      <main id="main" style={{ minHeight: 0, display: "grid" }} tabIndex={-1}>
        {view === "explore" && <ExploreView />}
        {view === "backtest" && <BacktestView />}
        {view === "map" && <MapView />}
        {view === "graph" && <GraphPage />}
        {view === "company" && <CompanyView />}
        {view === "method" && <MethodView />}
      </main>
      <div aria-live="polite" className="sr-only">
        {toastMsg}
      </div>
      {toastMsg && <div className="toast">{toastMsg}</div>}
    </div>
  );
}
