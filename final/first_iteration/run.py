"""Run the medtech tender foresight pipeline.

    python run.py --list                          the stages, in order, with what each does
    python run.py <stage> [args...]               one stage, in this process
    python run.py <group>                         a group of stages, each in its own process, logged to
                                                  results/logs/<scheme>/<stage>.log
    python run.py --scheme 70_15_15 models        the same, with the chronological 70/15/15 evaluation
    python run.py heavy                           everything after the pulls, both schemes (the full rerun)
    python run.py models --from build_step3       resume a group at a stage

Groups: pulls, region, data, models, pages, all (= data + models + pages), heavy.
The region group (iteration 1) needs data_raw/ted/ from pull_ted_history, which is not kept in the repo; its saved
outputs (data/panel_region_year.parquet, results/B_feature_relevance.csv) feed build_panel.
The scheme only changes how models are evaluated (see pipeline/common.py); data is built once.
The pulls hit public APIs and take hours (TED rate-limits); they are never part of `all`."""
import argparse, importlib, os, subprocess, sys, time, pathlib

ROOT = pathlib.Path(__file__).resolve().parent
STAGES = [  # (group, stage, module, what it does, former script)
    ("pulls", "pull_ted_history", "pull_ted", "TED notices with any CPV 33 code, Nov 2016 on (region model)", "01"),
    ("pulls", "pull_ted_buyers", "pull_ted", "TED medtech notices with buyer and eForms fields", "06"),
    ("pulls", "pull_ted_institutions", "pull_ted", "TED health building, maintenance and medical IT notices", "10"),
    ("pulls", "pull_ted_calls", "pull_ted", "TED medtech call and PIN content: lots, criteria, values (step 6)", "new"),
    ("pulls", "pull_b_sources", "pull_sources", "Eurostat, cohesion and World Bank B data", "02"),
    ("pulls", "pull_opentender", "pull_sources", "OpenTender medtech records, 30 countries", "16"),
    ("pulls", "pull_eudamed", "pull_sources", "EUDAMED actors (official API)", "17"),
    ("pulls", "pull_rrf", "pull_sources", "RRF health projects (slow on purpose, about 3 hours)", "18"),
    ("pulls", "extract_cocir", "pull_sources", "COCIR equipment age from the PDFs", "19"),
    ("pulls", "pull_nuts_points", "pull_sources", "GISCO NUTS label points for the dashboard map", "new"),
    ("pulls", "pull_buyer_addresses", "pull_ted", "Buyer postal addresses from TED (dashboard map)", "new"),
    ("pulls", "geocode_buyers", "pull_sources", "Geocode buyer addresses with Nominatim (about an hour)", "new"),
    ("region", "build_region_panel", "region", "Iteration 1: NUTS2 x year panel", "03"),
    ("region", "region_relevance", "region", "Iteration 1: which B data helps (both splits)", "04"),
    ("region", "region_outlook", "region", "Iteration 1: challenge check and 2027 region outlook", "05"),
    ("data", "build_panel", "panel", "Notice table (eForms versions marked) and buyer x CPV x quarter panel", "07"),
    ("data", "build_institution_features", "panel", "Institution features (I_)", "12"),
    ("data", "build_national_tenders", "panel", "National-only tenders from OpenTender", "20"),
    ("data", "build_new_signal_features", "panel", "National history, COCIR and RRF features", "21"),
    ("data", "build_hannes_signal_features", "panel", "Hannes's Predikt signals on the panel (HE_, HF_, HM_, HH_, HK_)", "26"),
    ("models", "evaluate_call_model", "call_model", "Call model: A vs B families, importance, ablation", "08"),
    ("models", "profile_quiet_pairs", "call_model", "Quiet pairs: test scores and profiles", "11"),
    ("models", "test_institution_signals", "call_model", "Do institution features help?", "13"),
    ("models", "test_new_signals", "call_model", "Do national history, COCIR and RRF help?", "22"),
    ("models", "test_hannes_signals", "call_model", "Do Hannes's Predikt signals help?", "27"),
    ("models", "build_feed", "feed", "Incumbent model (TED), challenge check, 2027 call feed", "09"),
    ("models", "build_quiet_pairs", "feed", "Quiet pairs list with institution signals (quiet_pairs_2027.csv)", "15"),
    ("models", "build_step3", "incumbents", "Whiteboard step 3: filters, link model, incumbents, newcomers", "23"),
    ("models", "build_deals", "deals", "Deal types 1-3: open renewals, new categories, new buyers", "25"),
    ("models", "match_suppliers", "match", "Whiteboard step 4: match tenders to suppliers", "new"),
    ("models", "build_graph", "graph", "Whiteboard step 5: TenderKG-style graph and the feed per company", "new"),
    ("models", "build_briefs", "brief", "Whiteboard step 6: predicted call briefs, with a backtest", "new"),
    ("pages", "dashboard_data", "dashboard", "JSON for the React dashboard (dashboard/public/data/)", "new"),
]
BY_NAME = {s[1]: s for s in STAGES}
GROUPS = {g: [s[1] for s in STAGES if s[0] == g] for g in ("pulls", "region", "data", "models", "pages")}
GROUPS["all"] = GROUPS["data"] + GROUPS["models"] + GROUPS["pages"]


def run_one(stage, args):
    _, _, module, _, _ = BY_NAME[stage]
    sys.argv = [stage] + list(args)
    sys.path.insert(0, str(ROOT))
    if stage == "region_relevance":            # both splits, as before
        m = importlib.import_module(f"pipeline.{module}")
        for split in ("late", "early"):
            os.environ["SPLIT"] = split
            m.region_relevance()
        return
    getattr(importlib.import_module(f"pipeline.{module}"), stage)()


def run_many(stages, scheme):
    logs = ROOT / "results" / "logs" / scheme
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SPLIT_SCHEME=scheme)
    for st in stages:
        t = time.time()
        print(f"{time.strftime('%H:%M:%S')} [{scheme}] {st} ...", flush=True)
        with open(logs / f"{st}.log", "w") as fh:
            r = subprocess.run([sys.executable, str(ROOT / "run.py"), st], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        print(f"{time.strftime('%H:%M:%S')} [{scheme}] {st} {'ok' if r.returncode == 0 else 'FAILED'} "
              f"({(time.time() - t) / 60:.1f} min)", flush=True)
        if r.returncode != 0:
            print(f"see {logs / (st + '.log')}", flush=True)
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="a stage or a group")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    ap.add_argument("--scheme", default=os.environ.get("SPLIT_SCHEME", "asis"), choices=("asis", "70_15_15"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", help="with a group: start at this stage (resume after a failure)")
    a = ap.parse_args()
    if a.list or not a.target:
        for g, st, mod, what, old in STAGES:
            print(f"{g:7} {st:28} pipeline/{mod}.py{'':4} {what}  (was {old})")
        return
    if a.target == "heavy":
        ok = run_many(GROUPS["all"], "asis")
        ok = ok and run_many(GROUPS["models"], "70_15_15")
        sys.exit(0 if ok else 1)
    if a.target in GROUPS:
        st = GROUPS[a.target]
        if a.start:
            st = st[st.index(a.start):]
        sys.exit(0 if run_many(st, a.scheme) else 1)
    if a.target not in BY_NAME:
        sys.exit(f"unknown stage or group {a.target!r}; see python run.py --list")
    os.environ["SPLIT_SCHEME"] = a.scheme
    run_one(a.target, a.args)


if __name__ == "__main__":
    main()
