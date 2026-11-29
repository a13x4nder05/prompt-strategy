#!/bin/bash
# Full building-projects pipeline, unattended and resumable. Each step retries up to 3 times.
# Launch detached: setsid nohup bash building_projects/run_all.sh > building_projects/results/run_all.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
B=building_projects
step() { for i in 1 2 3; do echo "$(date +%T) [$1] try $i"; python -W ignore "$B/$1" > "$B/results/${1%.py}.log" 2>&1 && { echo "$(date +%T) [$1] ok"; return 0; }; sleep 30; done; echo "$(date +%T) [$1] FAILED"; }
step 02_pull_hilma_all.py           # resumes from the last datePublished
step 01_italy_projects_to_contracts.py  # reuses the downloaded zip and filtered parquet
step 03_train_italy.py
step 04_finland_chains.py
step 05_predict_finland.py
step 06_report_html.py
python - <<'PY'
import json, pathlib
r = pathlib.Path("building_projects/results"); p = json.loads((r / "poc_counts.json").read_text()); m = json.loads((r / "train_metrics.json").read_text())
so = p["same_owner_0_48m"]
s = ["# Building projects: summary", "",
     f"- Health building projects (Italy OpenCUP, sector 05/30): {p['by_kind']['health_building']:,}; equipment CUPs: {p['by_kind']['medtech_equipment']:,}",
     f"- Medtech contracts directly linked to a health CUP: {p['direct']['medtech_contracts']:,} across {p['direct']['projects']:,} projects",
     f"- Same-owner medtech 0-48 m after start: {so['projects_with_followups']:,} projects; lag quartiles {so['lag_months_quartiles_all_pairs']}",
     f"- Classifier: test AUC {m['classifier']['auc']}, precision top 1% {m['classifier']['precision_top1pct']} (base {m['classifier']['test_pos_rate']:.3f})",
     f"- Timing (building works): median abs err {m['aft_building_works']['median_abs_err_months']} m vs baseline {m['aft_building_works']['baseline_train_median_abs_err_months']} m",
     "", "## By category", ""] + [f"- {k}: {v:,}" for k, v in p["health_buildings_by_category"].items()] + ["", (r / "fi_demo_candidates.md").read_text()]
(r / "SUMMARY.md").write_text("\n".join(s), encoding="utf-8")
PY
git add $B/*.py $B/*.sh $B/models/*.json $B/results/*.json $B/results/*.md $B/results/*.html $B/results/fi_chains.csv $B/results/category_to_cpv4.csv $B/results/health_buildings_by_year.csv
git -c user.name=Claude -c user.email=noreply@anthropic.com commit -qm "run_all: refresh building-projects results

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && echo "$(date +%T) committed"
GIT_TERMINAL_PROMPT=0 git push origin building-projects && echo "$(date +%T) pushed" || echo "$(date +%T) push failed (no GitHub credentials on this server); commits are local"
echo "$(date +%T) ALL DONE"
