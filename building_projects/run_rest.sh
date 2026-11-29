#!/bin/bash
# Unattended: retrain Italy models, build Finnish chains, commit results locally (data_raw/.env never committed).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
$PY building_projects/03_train_italy.py > building_projects/results/03_train.log 2>&1; echo "train exit $?"
$PY building_projects/04_finland_chains.py > building_projects/results/04_finland.log 2>&1; echo "finland exit $?"
$PY building_projects/05_predict_finland.py > building_projects/results/05_predict.log 2>&1
$PY building_projects/06_report_html.py
git add building_projects/03_train_italy.py building_projects/04_finland_chains.py building_projects/run_rest.sh \
  building_projects/models/*.json building_projects/results/train_metrics.json building_projects/results/fi_chains.csv \
  building_projects/results/fi_demo_candidates.md building_projects/results/fi_predictions.json building_projects/results/demo.html building_projects/05_predict_finland.py building_projects/06_report_html.py building_projects/results/*.log
git -c user.name=Claude -c user.email=noreply@anthropic.com commit -qm "Italy XGBoost classifier + AFT timing models, Finnish Hilma demo chains

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && echo committed
git push -q origin building-projects 2>&1 | tail -1
