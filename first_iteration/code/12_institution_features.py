"""Quiet-pairs study, step 12: institution-level features for each buyer and cutoff (family prefix I_).

From step 10's TED pull of what hospitals buy besides medtech, matched to the panel's buyers by the same
country + normalised name key as step 7. Only notices published before the cutoff count.
  I_build_*   construction of health facilities (45215*): calls and awards in 3 years, months since the last
  I_maint_*   repair and maintenance of medical equipment (50421*): calls and awards in 2 years, months since,
              maintenance contracts ending in the next 12 months (eForms only)
  I_it_*      medical information systems (48814*): calls in 2 years, months since
  I_eu_funds  any of these notices in 3 years flagged with an EU funds programme (eForms only)
  I_type      buyer type read from its name (step 11's keywords), and I_legal / I_activity: TED's own
              buyer-legal-type and main-activity, the buyer's most common value in these notices
Output: data/panel_institution.parquet (panel keys + I_ columns)."""
import glob, json, pathlib, importlib.util
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = pathlib.Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, CODE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s7 = load("s7", "07_build_buyer_panel.py")
s11 = load("s11", "11_quiet_pairs_profile.py")


def first(x):
    return x[0] if isinstance(x, list) and x else (x if isinstance(x, str) else None)


def load_inst():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data_raw" / "ted_inst" / "ted_inst_*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                x = json.loads(line)
                name = s7.norm_name(first(x.get("buyer-name")))
                pub = pd.to_datetime((x.get("publication-date") or "")[:10], errors="coerce")
                if not name or pd.isna(pub):
                    continue
                cpv = x.get("classification-cpv") or []
                t = x.get("notice-type") or ""
                ends = [pd.to_datetime(e[:10], errors="coerce") for e in x.get("contract-duration-end-date-lot") or []]
                rows.append(dict(
                    pubno=x.get("publication-number"), pub=pub,
                    buyer=(s7.ISO3.get(first(x.get("buyer-country"))) or "XX") + "|" + name,
                    kind="call" if t.startswith("cn-") else "award" if t.startswith(("can-standard", "can-social")) else "other",
                    build=any(c.startswith("45215") for c in cpv), maint=any(c.startswith("50421") for c in cpv),
                    it=any(c.startswith("48814") for c in cpv),
                    end=min([e for e in ends if pd.notna(e)], default=pd.NaT),
                    eu=bool(x.get("eu-funds-programme-lot")),
                    legal=first(x.get("buyer-legal-type")), activity=first(x.get("main-activity"))))
    return pd.DataFrame(rows).drop_duplicates("pubno")


def features(p, d):
    d = d[d.buyer.isin(set(p.buyer))]
    out = []
    for c in sorted(p.cutoff.unique()):
        c = pd.Timestamp(c)
        pre = d[d.pub < c]
        age = (c - pre.pub).dt.days / 30.44
        f = pd.DataFrame(index=pd.Index(p.loc[p.cutoff == c, "buyer"].unique(), name="buyer"))

        def cnt(mask, months):
            return pre[mask & (age < months)].groupby("buyer").size()

        def since(mask):
            last = pre[mask].groupby("buyer").pub.max()
            return (c - last).dt.days / 30.44 if len(last) else pd.Series(dtype=float)
        for fam in ("build", "maint", "it"):
            m = pre[fam]
            win = 36 if fam == "build" else 24
            f[f"I_{fam}_calls"] = cnt(m & (pre.kind == "call"), win)
            f[f"I_{fam}_awards"] = cnt(m & (pre.kind == "award"), win)
            f[f"I_{fam}_months_since"] = since(m)
        e = pre[pre.maint & pre.end.notna()]
        f["I_maint_ends_next12"] = e[(e.end >= c) & (e.end < c + pd.Timedelta(days=365))].groupby("buyer").size()
        f["I_eu_funds"] = pre[pre.eu & (age < 36)].groupby("buyer").size()
        cnt_cols = [k for k in f if not k.endswith("months_since")]
        f[cnt_cols] = f[cnt_cols].fillna(0)
        f["cutoff"] = c
        out.append(f.reset_index())
    f = pd.concat(out, ignore_index=True)
    mode = lambda s: s.dropna().value_counts().index[0] if s.notna().any() else None
    meta = d.groupby("buyer").agg(I_legal=("legal", mode), I_activity=("activity", mode))
    return f.join(meta, on="buyer")


if __name__ == "__main__":
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet",
                        columns=["pair", "buyer", "cpv4", "cutoff", "buyer_name"])
    d = load_inst()
    print("institution notices", len(d), "matched to panel buyers", round(d.buyer.isin(set(p.buyer)).mean(), 3),
          "panel buyers with any", round(pd.Series(p.buyer.unique()).isin(set(d.buyer)).mean(), 3))
    f = features(p, d)
    types = p.drop_duplicates("buyer").set_index("buyer").buyer_name.apply(s11.buyer_type).rename("I_type")
    out = p[["pair", "buyer", "cutoff"]].merge(f, on=["buyer", "cutoff"], how="left").join(types, on="buyer")
    out.to_parquet(ROOT / "data" / "panel_institution.parquet")
    print(out.drop(columns=["pair", "buyer", "cutoff"]).describe(include="all").T.iloc[:, :4].to_string())
