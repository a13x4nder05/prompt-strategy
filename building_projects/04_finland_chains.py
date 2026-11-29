"""Building projects, step 4 (Finland): health buyers' design -> construction -> medtech notice chains in Hilma.

Hilma's avp index (data_raw/hilma_notices.jsonl) covers 2017-01..2023-08-31 (pre-eForms notices only; eForms from
2023-09 are not in it), so chains for projects whose medtech buying is 2024+ are cut off at 2023-08.

Health buyer = organisation name matching hospital districts, wellbeing services counties, HUS, joint municipal
authorities, hospital property companies. For each buyer: design notices (CPV 71*) and construction notices (45*,
45215* = health buildings) whose titles mention a health building, then medtech notices (331*, 33000000) after the
first such construction notice. Named targets: Assi (Kanta-Häme, Hämeenlinna) and Uusi Tays (Pirkanmaa).

Outputs: results/fi_chains.csv (one row per buyer), results/fi_chain_notices.csv (the notices),
results/fi_demo_candidates.md
Usage: python 04_finland_chains.py
"""
import json, pathlib, re
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
BUYER = re.compile(r"(?i)sairaanhoitopiir|hyvinvointialue|\bHUS\b|helsingin ja uudenmaan|kuntayhtym|sairaala|"
                   r"\btays\b|oma häme|soite|eksote|siun sote|essote|kainuun sote|sote-kuntayhtym|"
                   r"perusturva|terveydenhuol|kiinteistö.*(sairaal|tays|sote)")
HEALTH_BLD = re.compile(r"(?i)sairaal|terveyskeskus|terveysasem|hyvinvointikesk|päivystys|sote-kesk|sotekesk|"
                        r"\btays\b|\bassi\b|uusi .*sairaala|leikkaus|psykiatri|synnytys|kuntoutus|vuodeosast|"
                        r"teho-osast|laborator|kuvantami|osastorakennus|lisärakennus|hoitokesk")


def cpvs(c):
    # Hilma returns cpvCodes as a list or as one string of '<8 digits> <label>' entries
    return re.findall(r"\b\d{8}\b", " ".join(c) if isinstance(c, list) else str(c or ""))


def main():
    d = pd.read_json(HERE / "data_raw" / "hilma_notices.jsonl", lines=True)
    d["date"] = pd.to_datetime(d.datePublished, utc=True, errors="coerce", format="ISO8601").dt.tz_localize(None)
    d["cpv"] = d.cpvCodes.apply(cpvs)
    d["title"] = d.projectTitle.fillna("").astype(str)
    d["org"] = d.organisationName.fillna("").astype(str)
    d = d[~d.isCorrigendum.fillna(False).astype(bool)]
    h = d[d.org.str.contains(BUYER)].copy()
    h["design"] = h.cpv.apply(lambda c: any(x.startswith("71") for x in c)) & h.title.str.contains(HEALTH_BLD)
    h["construction"] = h.cpv.apply(lambda c: any(x.startswith("45") for x in c)) & \
        (h.title.str.contains(HEALTH_BLD) | h.cpv.apply(lambda c: any(x.startswith("45215") for x in c)))
    h["medtech"] = h.cpv.apply(lambda c: any(x.startswith("331") or x == "33000000" for x in c))
    h["stage"] = np.select([h.design, h.construction, h.medtech], ["design", "construction", "medtech"], None)
    h = h.dropna(subset=["stage"])
    rows = []
    for org, g in h.groupby("org"):
        con = g[g.stage == "construction"]
        des = g[g.stage == "design"]
        med = g[g.stage == "medtech"]
        if con.empty and des.empty:
            continue
        first_con = con.date.min() if not con.empty else pd.NaT
        after = med[med.date >= first_con] if pd.notna(first_con) else med.iloc[0:0]
        rows.append({"org": org, "design_n": len(des), "first_design": des.date.min(),
                     "construction_n": len(con), "first_construction": first_con,
                     "construction_value_eur": pd.to_numeric(con.estimatedValue, errors="coerce").sum(),
                     "medtech_n": len(med), "medtech_after_construction_n": len(after),
                     "medtech_value_after_eur": pd.to_numeric(after.estimatedValue, errors="coerce").sum(),
                     "top_construction_titles": " | ".join(con.sort_values("date").title.str[:70].head(4)),
                     "top_design_titles": " | ".join(des.sort_values("date").title.str[:70].head(3))})
    ch = pd.DataFrame(rows)
    ch["chain_score"] = (ch.design_n.gt(0).astype(int) + ch.construction_n.gt(0).astype(int) +
                         ch.medtech_after_construction_n.gt(0).astype(int)) * 1000 + ch.medtech_after_construction_n
    ch = ch.sort_values("chain_score", ascending=False)
    ch.to_csv(RES / "fi_chains.csv", index=False)
    cols = ["date", "org", "stage", "type", "title", "cpv", "estimatedValue", "procurementProjectId", "id"]
    h[cols].sort_values(["org", "date"]).to_csv(RES / "fi_chain_notices.csv", index=False)

    named = {}
    for name, rx in {"Assi (Kanta-Häme)": r"(?i)\bassi\b|kanta-hämeen sairaanhoitopiiri|oma häme|kanta-hämeen hyvinvointialue",
                     "Uusi Tays (Pirkanmaa)": r"(?i)\btays\b|pirkanmaan sairaanhoitopiiri|pirkanmaan hyvinvointialue"}.items():
        g = h[h.org.str.contains(rx) | h.title.str.contains(rx)]
        named[name] = g[cols].sort_values("date")

    md = ["# Finnish demo chains (Hilma 2017-01..2023-08)", "",
          "Hilma's avp index ends 2023-08-31 (pre-eForms). Medtech buying after that is not in this data.", "",
          "## Top buyers with design -> construction -> medtech chains", "",
          "| buyer | design (first) | construction (first) | constr. est. EUR | medtech after constr. | medtech est. EUR |",
          "|---|---|---|---|---|---|"]
    for r in ch.head(25).itertuples():
        md.append(f"| {r.org} | {r.design_n} ({str(r.first_design)[:10]}) | {r.construction_n} ({str(r.first_construction)[:10]}) "
                  f"| {r.construction_value_eur:,.0f} | {r.medtech_after_construction_n} | {r.medtech_value_after_eur:,.0f} |")
    for name, g in named.items():
        md += ["", f"## {name}: {len(g)} notices", "", "| date | stage | buyer | title |", "|---|---|---|---|"]
        for r in g[g.stage != "medtech"].itertuples():
            md.append(f"| {str(r.date)[:10]} | {r.stage} | {r.org[:40]} | {r.title[:90]} |")
        m = g[g.stage == "medtech"]
        md.append(f"| | medtech x{len(m)} | {str(m.date.min())[:10]}..{str(m.date.max())[:10]} | "
                  f"{' ; '.join(m.title.str[:40].head(8))} |")
    (RES / "fi_demo_candidates.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
