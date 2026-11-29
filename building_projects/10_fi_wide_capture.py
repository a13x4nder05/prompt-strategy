"""Run sources/12_finland_wide.py (the EU-model Finland check, written by the other building-projects session)
unchanged, but keep its full feature rows so the demo can show decision paths for the EU model too.

Its result files are redirected to a scratch folder (the originals in results/ stay as committed). The feature
frame passed to eu.to_x() is captured (it later gains p, t_q10/50/90 and the calibrated bands in place).

Outputs: data/fi_wide_features.parquet (project x group: all model features, p, quantiles, bands, outcome),
         data/fi_wide_projects.parquet, data/fi_wide_calls.parquet
Usage: python 10_fi_wide_capture.py [scratch_dir]
"""
import importlib.util, pathlib, sys, tempfile
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"


def main():
    scratch = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    scratch.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("fiw", HERE / "sources" / "12_finland_wide.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.RES = scratch
    cap = {}
    orig = m.eu.to_x

    def to_x(df, cols, cats):
        if "pid" in df.columns and "next_m" in df.columns:
            cap["rows"] = df
        return orig(df, cols, cats)
    m.eu.to_x = to_x
    orig_csv = pd.DataFrame.to_csv
    m.main()
    rows = cap["rows"]
    rows.drop(columns=[c for c in rows.columns if rows[c].dtype == object and c not in ("owner", "group", "P_facility", "P_work", "pid")],
              errors="ignore").to_parquet(DATA / "fi_wide_features.parquet", index=False)
    calls = pd.read_csv(scratch / "fi_wide_medtech_calls.csv", parse_dates=["date"])
    calls.to_parquet(DATA / "fi_wide_calls.parquet", index=False)
    out = pd.read_csv(scratch / "fi_wide_rows.csv")
    out.drop_duplicates("pid")[["pid", "region", "buyer", "title", "cutoff", "sources", "urls", "scored", "both_sources"]].to_parquet(
        DATA / "fi_wide_projects.parquet", index=False)
    print("captured", rows.shape, "projects", out.pid.nunique(), "calls", len(calls))


if __name__ == "__main__":
    main()
