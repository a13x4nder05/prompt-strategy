"""Smoke test for the submitted medtech tender-foresight pipeline.

Run from the repository root:  .venv/bin/python final/smoke_test.py
Add --run to also rerun the call feed stage (about 4 minutes).

Checks that the packages import, the pipeline lists its stages, the key outputs exist
with the columns the dashboard and this folder rely on, and the headline numbers in
final/results/metrics.json still match the files they were taken from.
"""
import importlib, json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
FI = ROOT / "final" / "first_iteration"
PY = sys.executable
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        fails.append(name)


# 1. packages
for mod in ["pandas", "numpy", "sklearn", "xgboost", "lightgbm", "statsmodels", "scipy", "rapidfuzz", "pyarrow"]:
    try:
        importlib.import_module(mod)
        check(f"import {mod}", True)
    except Exception as e:
        check(f"import {mod}", False, str(e))

# 2. pipeline entry point
r = subprocess.run([PY, "run.py", "--list"], cwd=FI, capture_output=True, text=True)
n = sum(1 for l in r.stdout.splitlines() if "pipeline/" in l)
check("run.py --list", r.returncode == 0 and n >= 30, f"{n} stages")

if "--run" in sys.argv:
    r = subprocess.run([PY, "run.py", "build_feed"], cwd=FI, capture_output=True, text=True)
    check("run.py build_feed", r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1][:120])

# 3. key outputs
import pandas as pd

outputs = {
    "results/buyer_level/feed_2027_probable.csv": ["buyer_name", "cpv_group", "p_call_12m", "expected_window", "evidence", "stage", "call_model"],
    "results/buyer_level/feed_2027_early_warnings.csv": ["buyer_name", "p_call_12m", "evidence"],
    "results/step3/step3_tenders_2027.csv": ["stage", "likely_suppliers_top5"],
    "results/deals/deals_2027.csv": [],
    "results/step5/step5_tenders_2027.csv": [],
    "results/step6/step6_briefs_2027.csv": [],
}
for rel, cols in outputs.items():
    f = FI / rel
    if not f.exists():
        check(rel, False, "missing")
        continue
    df = pd.read_csv(f, nrows=2000, low_memory=False)
    miss = [c for c in cols if c not in df.columns]
    check(rel, len(df) > 0 and not miss, f"{len(df)}+ rows" + (f", missing {miss}" if miss else ""))

feed = pd.read_csv(FI / "results/buyer_level/feed_2027_probable.csv", low_memory=False)
check("feed probabilities in [0, 1]", feed.p_call_12m.between(0, 1).all())
check("feed has evidence on >= 95% of rows", feed.evidence.notna().mean() >= 0.95, f"{feed.evidence.notna().mean():.3f}")
check("no UK buyers in feed", not (feed.country == "UK").any() and not (feed.country == "GB").any())

# 4. headline numbers match their sources
m = json.loads((ROOT / "final/results/metrics.json").read_text())
alerts = json.loads((ROOT / "third-iteration/models/late-rescored/alerts-backtest-quiet-H3-k25.json").read_text())
check("alert precision matches backtest", abs(alerts["precision"] - m["early_warning_alerts"]["precision"]) < 1e-6)
bl = json.loads((FI / "results/buyer_level/model_summary.json").read_text())
check("model_summary.json readable", isinstance(bl, dict))

# 5. dashboard data present (built with: python run.py dashboard_data)
d = FI / "dashboard/public/data"
check("dashboard data", d.exists() and any(d.iterdir()), str(d.relative_to(ROOT)))

print(f"\n{'ALL PASSED' if not fails else f'{len(fails)} FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
