#!/bin/bash
# Rebuild buyer clusters, retrain the EU chain model with them, and score per country (before/after files side by side).
cd "$(dirname "$0")/../.." || exit 1
PY=".venv/bin/python -W ignore"
$PY building_projects/sources/15_buyer_aliases.py > building_projects/results/15_alias.log 2>&1 && echo "$(date +%T) aliases ok"
EU_ALIASES=1 $PY building_projects/sources/11_eu_chain.py > building_projects/results/11_eu_chain_alias.log 2>&1 && echo "$(date +%T) chain ok"
EU_ALIASES=1 $PY building_projects/sources/13_eu_country_eval.py > building_projects/results/13_country_alias.log 2>&1 && echo "$(date +%T) country ok"
echo "$(date +%T) ALL DONE"
