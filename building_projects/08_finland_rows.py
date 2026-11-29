"""Building projects v2, Finland: health building projects from Hilma, as of the cutoff, with what happened after.

Project = a construction notice (CPV 45*) from a health buyer whose title names a health building, deduplicated by
buyer + normalised title (first notice = cutoff). Construction work types only (new, expansion, renovation, other;
maintenance left out). Cutoff = the first construction notice: everything before it (design and earlier notices)
may be used, nothing after.
Features (fe.py): project text (title + short description + object descriptions of the construction notice and of
the buyer's design notices for the same building before the cutoff), units, law (VNa 583/2017: large 24/7 unit
regions get the s.4 unit set, other hospitals the s.5 joint emergency set), the buyer's medtech clock from Hilma
(one event per procurement project and CPV group, before the cutoff).
Outcomes within 36 months after the cutoff:
  y_might  the buyer publishes a medtech notice in the group (same definition as the Italian 'might' label)
  y_linked a medtech notice in the group whose title shares a distinctive word with the project title (a rough
           stand-in for Italy's CUP link; Hilma has no project identifier)
Hilma's avp index stops at 2023-08-31, so cutoffs after 2020-08-31 are only partly observed (flag 'observable').

Outputs: data/fi_rows.parquet, data/fi_projects.parquet, data/fi_med_events.parquet
Usage: python 08_finland_rows.py
"""
import pathlib, re, sys
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fe  # noqa: E402

DATA = HERE / "data"
H = 36
END = pd.Timestamp("2023-08-31")
BUYER = re.compile(r"(?i)sairaanhoitopiir|hyvinvointialue|\bHUS\b|helsingin ja uudenmaan|kuntayhtym|sairaala|"
                   r"\btays\b|oma häme|soite|eksote|siun sote|essote|kainuun sote|perusturva|terveydenhuol|"
                   r"kiinteistö.*(sairaal|tays|sote)")
HEALTH_BLD = re.compile(r"(?i)sairaal|terveyskeskus|terveysasem|hyvinvointikesk|päivystys|sote-kesk|sotekesk|"
                        r"\btays\b|\bassi\b|leikkaus|psykiatri|synnytys|kuntoutus|vuodeosast|teho-osast|laborator|"
                        r"kuvantami|osastorakennus|lisärakennus|hoitokesk|hoivakoti|palvelutalo")
STOP = set("sairaala sairaalan hankinta hankintа urakka urakan rakennus rakennuksen rakentaminen peruskorjaus "
           "kokonaisurakka keskussairaala keskussairaalan kuntayhtymä kuntayhtymän sairaanhoitopiirin hyvinvointialue "
           "hyvinvointialueen palvelut laitteet laitteiden hankintailmoitus keskeytysilmoitus tietopyyntö "
           "puitejärjestely toimitus kilpailutus uusi uuden osalta vuosille".split())


def norm_title(t):
    t = re.sub(r"(?i)keskeytysilmoitus|tietopyyntö|markkinakartoitus|korjausilmoitus|\(.*?\)|\d+/\w+/\d+|g\d{3,}", " ", str(t))
    return re.sub(r"\s+", " ", t).strip().lower()


def words(t):
    return {w for w in re.findall(r"[a-zåäö]{5,}", str(t).lower()) if w not in STOP}


def main():
    d = pd.read_json(HERE / "data_raw" / "hilma_notices.jsonl", lines=True)
    d["date"] = pd.to_datetime(d.datePublished, utc=True, errors="coerce", format="ISO8601").dt.tz_localize(None)
    d = d[~d.isCorrigendum.fillna(False).astype(bool)].dropna(subset=["date"])
    d["cpv"] = d.cpvCodes.apply(fe_cpvs)
    d["org"] = d.organisationName.fillna("").astype(str)
    d["owner"] = d.organisationNationalRegistrationNumber.fillna("").astype(str).str.replace(r"\s", "", regex=True)
    d.loc[d.owner.eq(""), "owner"] = d.org.str.lower()
    d["title"] = d.projectTitle.fillna("").astype(str)
    d["text"] = (d.title + " " + d.projectShortDescription.fillna("").astype(str) + " " + d.objectDescriptions.fillna("").astype(str))
    h = d[d.org.str.contains(BUYER)].copy()

    med = h[h.cpv.apply(lambda c: any(x.startswith("331") or x == "33000000" for x in c))].copy()
    med["groups"] = med.cpv.apply(lambda c: sorted({x[:4] for x in c if x.startswith("331") or x == "33000000"}))
    med = med.explode("groups").rename(columns={"groups": "group"})
    med.loc[~med.group.isin(fe.GROUPS), "group"] = "3310"
    med = med.sort_values("date").drop_duplicates(["owner", "procurementProjectId", "group"])
    med[["owner", "org", "group", "date", "title", "id", "procurementProjectId", "estimatedValue", "type"]].to_parquet(DATA / "fi_med_events.parquet", index=False)

    con = h[h.cpv.apply(lambda c: any(x.startswith("45") for x in c)) & h.title.str.contains(HEALTH_BLD)].copy()
    con["key"] = con.owner + "|" + con.title.map(norm_title)
    con = con.sort_values("date")
    des = h[h.cpv.apply(lambda c: any(x.startswith("71") for x in c)) & h.title.str.contains(HEALTH_BLD)]
    projs = []
    for key, g in con.groupby("key", sort=False):
        f = g.iloc[0]
        wt = fe.work_type_fi(f.title)
        if wt == "maintain":
            continue
        w = words(f.title)
        prior_design = des[(des.owner == f.owner) & (des.date < f.date) & des.title.map(lambda t: bool(words(t) & w))]
        text = f.text + " " + " ".join(prior_design.text)
        val = pd.to_numeric(g.estimatedValue, errors="coerce").max()
        projs.append({"pid": f"FI-{int(f.id)}", "owner": f.owner, "org": f.org, "title": f.title.strip(),
                      "cutoff": f.date, "text": text[:4000], "value": val if val and val > 0 else np.nan, "P_work": wt,
                      "P_facility": fe.facility_fi(f.title + " " + f.org), "notice_id": int(f.id),
                      "procurement_id": int(f.procurementProjectId), "design_notices": prior_design.id.astype(int).tolist(),
                      "design_titles": prior_design.title.tolist()[:5]})
    p = pd.DataFrame(projs)
    p = p[p.P_facility != "other"].reset_index(drop=True)
    p["P_log_cost"] = np.log1p(p.value).astype("float32")
    p["P_year"] = p.cutoff.dt.year
    p["P_text_len"] = p.text.str.len().astype("float32")
    p = pd.concat([p, fe.unit_flags(p.text, "fi")], axis=1)
    hosp_new = (p.P_facility == "hospital") & (p.P_work.isin(["new", "expand"]) | p.U_new_hospital.eq(1))
    laaja = p.org.str.contains(fe.FI_LAAJA_REGIONS)
    p["law_set"] = np.where(hosp_new & laaja, 2, np.where(hosp_new, 3, 0)).astype("int8")
    p["observable"] = p.cutoff <= END - pd.DateOffset(months=H)
    p.to_parquet(DATA / "fi_projects.parquet", index=False)

    rows = p.loc[p.index.repeat(len(fe.GROUPS))].reset_index(drop=True)
    rows["group"] = fe.GROUPS * len(p)
    rows = fe.normalize_counts(fe.clock(rows, med[["owner", "group", "date"]]))
    rows = fe.add_rules(rows, "law_set")
    rows["y_might"] = (rows.next_m <= H).astype("int8")
    # linked: medtech notice in the group, within H after the cutoff, sharing a distinctive word with the title
    mw = med.assign(w=med.title.map(words))
    link = np.zeros(len(rows), dtype="int8")
    link_m = np.full(len(rows), np.nan, dtype="float32")
    for i, r in rows.iterrows():
        pw = words(r.title)
        if not pw:
            continue
        m = mw[(mw.owner == r.owner) & (mw.group == r.group) & (mw.date >= r.cutoff) &
               (mw.date <= r.cutoff + pd.DateOffset(months=H))]
        m = m[m.w.map(lambda w: bool(w & pw))]
        if len(m):
            link[i], link_m[i] = 1, (m.date.min() - r.cutoff).days / 30.44
    rows["y_linked"], rows["linked_m"] = link, link_m
    rows.drop(columns=["text"]).to_parquet(DATA / "fi_rows.parquet", index=False)
    print("projects", len(p), "observable", int(p.observable.sum()), p.P_facility.value_counts().to_dict(),
          p.P_work.value_counts().to_dict(), "law sets", p.law_set.value_counts().to_dict())
    print("rows", len(rows), "might", int(rows.y_might.sum()), "linked", int(rows.y_linked.sum()))


def fe_cpvs(c):
    return re.findall(r"\b\d{8}\b", " ".join(map(str, c)) if isinstance(c, list) else str(c or ""))


if __name__ == "__main__":
    main()
