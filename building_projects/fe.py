"""Shared features for the building-project tender model (Italy training, Finland verification).

Every feature is computed as of a cutoff date and uses only data dated before it. The families follow
first_iteration/code/07-08 (buyer x CPV group panel), so results can be compared:

  P_  project: facility type, work type, log cost, start year, text length
  U_  units named in the project text (Italian and Finnish keywords): ICU, operating theatre, ER, imaging, ...
  R_  rules: CPV groups the units require. Equipment per unit comes from Italian law (DPR 14/1/1997, Emilia-Romagna
      DGR 327/2004 for ICU, AGENAS CdC hub list, DM 77/2022); which units a hospital must have comes from DM 70/2015
      (Italy) or VNa 583/2017 sections 4, 5, 9, 17, 18 (Finland). Finnish law fixes units, never equipment.
  A_  the buyer's clock (signal A of first_iteration step 7): the owner's own tenders in the group before the cutoff
  IT_ Italy-only administrative codes (not transferable to Finland)

Groups: 4-digit medtech CPV groups 3300, 3310..3319.
"""
import re
import numpy as np, pandas as pd

GROUPS = ["3300"] + [f"331{i}" for i in range(10)]
GROUP_NAMES = {"3300": "Medical equipment, generic", "3310": "Medical equipment (33100000)",
               "3311": "Imaging (X-ray, CT, MRI, ultrasound)", "3312": "Recording & exploration (ECG, ...)",
               "3313": "Dental", "3314": "Medical consumables", "3315": "Radiotherapy, physio, ventilation",
               "3316": "Operating techniques, endoscopy", "3317": "Anaesthesia & resuscitation",
               "3318": "Functional support (dialysis, defibrillators)", "3319": "Beds, pumps, monitors, sterilisers"}

# unit -> (Italian regex, Finnish regex)
UNITS = {
    "icu": (r"terapia intensiv|terapie intensiv|rianimazion|semintensiv|sub.?intensiv|utic",
            r"teho-osast|tehohoi|tehovalvon|valvontaosast|heräämö"),
    "or": (r"sala operator|sale operator|blocco operator|comparto operator|chirurgi",
           r"leikkaus|leiko|toimenpideyksik|operatiivi"),
    "er": (r"pronto soccorso|\bdea\b|emergenz|118", r"päivystys|ensiapu|yhteispäivystys|akuutti"),
    "imaging": (r"radiolog|diagnostica per immagini|\btac\b|\btc\b|risonanza|\brmn\b|mammograf|angiograf",
                r"kuvanta|röntgen|radiologi|magneetti|tietokonetomograf|\btt\b|\bmri\b|isotooppi"),
    "lab": (r"laborator", r"laborator"),
    "birth": (r"ostetric|punto nascita|neonat|sala parto|materno", r"synnyty|äitiys|vastasyntyn|lapsivuode|naistentau"),
    "dialysis": (r"dialisi|nefrolog", r"dialyysi|munuais"),
    "oncology": (r"oncolog|radioterap|acceleratore|bunker", r"syöpä|sädehoi|onkolog|kiihdytin"),
    "cardio": (r"cardiolog|emodinamic|elettrofisiolog|cardiochirurg", r"sydän|kardiolog|angiografi|katetri"),
    "endoscopy": (r"endoscop", r"endoskop|tähystys"),
    "ward": (r"degenz|reparto|posti letto|padiglione", r"vuodeosast|osastorakennus|potilashuone|osasto"),
    "outpatient": (r"casa della comunit|case della comunit|casa di comunit|ambulator|poliambulator|consultori",
                   r"poliklinik|vastaanot|terveysasem|terveyskeskus|hyvinvointikesk|sote-kesk|sotekesk|neuvola"),
    "community_hosp": (r"ospedale di comunit|ospedali di comunit", r"terveyskeskussairaala|kotisairaala|akuuttiosast"),
    "rsa": (r"\brsa\b|residenza sanitaria|casa di riposo|residenza protetta",
            r"hoivakoti|palvelutalo|palveluasu|vanhainkoti|hoivayksik"),
    "psych": (r"psichiatr|\bspdc\b|salute mentale", r"psykiatri|mielenterv"),
    "rehab": (r"riabilitaz|fisioterap", r"kuntoutu|fysioterap"),
    "sterile": (r"sterilizzaz|centrale di steril", r"välinehuol|sterilo"),
    "new_hospital": (r"nuovo ospedale|nuovo presidio|nuovo polo|realizzazione del nuovo|nuova sede",
                     r"uusi sairaala|uuden sairaalan|uudisrakennu|kantasairaala|sairaalahanke|\bassi\b|uusi tays"),
}
# unit -> CPV groups it requires, with the source of the equipment list
RULES = {
    "icu": (["3315", "3317", "3318", "3319", "3312"], "DPR 14/1/1997 ICU list; ER DGR 327/2004 per bed: 1 ventilator +1 per 6-8, 2 syringe + 1 volumetric pump, monitor"),
    "or": (["3316", "3317", "3319", "3311", "3312"], "DPR 14/1/1997 per OR: table, anaesthesia machine, ventilator, monitor, electrosurgical unit, 2 aspirators, lamp; image intensifier per group"),
    "er": (["3312", "3318", "3319", "3311"], "DPR 14/1/1997 ER; DM 70/2015 DEA I: at least CT and ultrasound"),
    "imaging": (["3311"], "DPR 14/1/1997 radiology; DM 70/2015"),
    "birth": (["3312", "3319", "3311", "3317"], "DPR 14/1/1997 delivery suite (CTG, delivery beds, neonatal resuscitation)"),
    "dialysis": (["3318"], "Regional accreditation (dialysis not in DPR 1997)"),
    "oncology": (["3315", "3311"], "DPR 14/1/1997 radiotherapy"),
    "cardio": (["3311", "3318", "3312"], "DM 70/2015 (cath lab, coronary care)"),
    "endoscopy": (["3316"], "Regional accreditation"),
    "ward": (["3319", "3318", "3312"], "DPR 14/1/1997 ward: emergency trolley with cardiomonitor, defibrillator, manual ventilation"),
    "outpatient": (["3311", "3312", "3318"], "AGENAS CdC hub: ultrasound, ECG, Holters, spirometer, OCT; monitor-defibrillator per floor"),
    "community_hosp": (["3319", "3318"], "Intesa 17/CSR 2020 OdC: oxygen, nurse call, anti-decubitus aids, emergency kit"),
    "rsa": (["3319"], "DPR 14/1/1997 RSA: anti-decubitus beds, mattresses, cushions"),
    "rehab": (["3315", "3319"], "DPR 14/1/1997 rehab gym"),
    "sterile": (["3319"], "DPR 14/1/1997 sterilisation"),
}
# law: which units a facility must contain
LAW_IT_DEA1 = ["er", "imaging", "icu", "cardio", "or", "lab"]          # DM 70/2015, DEA I hospital
LAW_FI_LAAJA = ["er", "icu", "or", "imaging", "lab", "birth", "cardio", "psych"]   # VNa 583/2017 s.4, s.9, s.17
LAW_FI_YHTEIS = ["er", "imaging", "lab"]                                # VNa 583/2017 s.5, s.9
# Health Care Act 50 s.3: regions obliged to run a large 24/7 emergency unit (12; to verify against Finlex)
FI_LAAJA_REGIONS = r"(?i)helsingin ja uudenmaan|\bHUS\b|varsinais-suom|satakun|pirkanma|päijät-häm|etelä-karjal|" \
                   r"pohjois-karjal|siun sote|pohjois-savo|keski-suom|etelä-pohjanma|pohjois-pohjanma|lapin"

FACILITY_IT = {"111": "hospital", "150": "territorial", "130": "territorial", "153": "rsa"}


def work_type_it(t):
    t = str(t or "").upper()
    for k, v in (("NUOVA REALIZZAZIONE", "new"), ("AMPLIAMENTO", "expand"), ("RISTRUTTURAZIONE", "renovate"),
                 ("RECUPERO", "renovate"), ("RESTAURO", "renovate"), ("MANUTENZIONE", "maintain"),
                 ("FORNITURA", "supply"), ("ACQUISTO", "supply")):
        if k in t:
            return v
    return "other"


def work_type_fi(t):
    t = str(t or "").lower()
    if re.search(r"huolto|kunnossapi|ylläpi", t):
        return "maintain"
    if re.search(r"peruskorja|saneera|muutosty|korjaus|remont|uusinta|sukitus|tilamuuto", t):
        return "renovate"
    if re.search(r"laajennu|lisärakennu|lisäsiipi", t):
        return "expand"
    if re.search(r"uudisrakennu|uusi |uuden |rakentamin|kantasairaala|allianssi|sairaalahanke", t):
        return "new"
    return "other"


def facility_fi(t):
    t = str(t or "").lower()
    if re.search(r"sairaal|tays|assi\b|keskussairaal|kantasairaal|psykiatri", t):
        return "hospital"
    if re.search(r"hoivakoti|palvelutalo|palveluasu|vanhainkoti", t):
        return "rsa"
    if re.search(r"terveysasem|terveyskeskus|hyvinvointikesk|sote|neuvola|vastaanot", t):
        return "territorial"
    return "other"


def unit_flags(text, lang):
    i = 0 if lang == "it" else 1
    t = pd.Series(text).fillna("").str.lower()
    return pd.DataFrame({f"U_{u}": t.str.contains(rx[i], regex=True).astype("int8") for u, rx in UNITS.items()})


LAWSETS = {0: [], 1: LAW_IT_DEA1, 2: LAW_FI_LAAJA, 3: LAW_FI_YHTEIS}


def add_rules(rows, law_col=None):
    """rows: project x group frame with U_* columns and optionally a law-set code column (LAWSETS key).
    Adds R_n_units (units in the text that need this group), R_required, R_law_required, R_any_required."""
    need = {g: [u for u, (gs, _) in RULES.items() if g in gs] for g in GROUPS}
    n = np.zeros(len(rows), dtype="int16")
    law = np.zeros(len(rows), dtype="int8")
    g = rows["group"].astype(str).to_numpy()
    codes = rows[law_col].to_numpy() if law_col else np.zeros(len(rows), dtype="int8")
    for grp, units in need.items():
        m = g == grp
        if not units or not m.any():
            continue
        n[m] = rows.loc[m, [f"U_{u}" for u in units]].sum(axis=1).to_numpy()
        for code, us in LAWSETS.items():
            if any(u in units for u in us):
                law[m & (codes == code)] = 1
    rows["R_n_units"], rows["R_required"], rows["R_law_required"] = n, (n > 0).astype("int8"), law
    rows["R_any_required"] = ((rows.R_required + rows.R_law_required) > 0).astype("int8")
    return rows


def explain_rules(units, law_units, group):
    """Human-readable reasons: which units in the project require this group, and the legal source."""
    out = []
    for u in sorted(set(units) | set(law_units)):
        if u in RULES and group in RULES[u][0]:
            out.append({"unit": u, "from": "text" if u in units else "law", "source": RULES[u][1]})
    return out


def clock(rows, events, owner_col="owner", date_col="cutoff"):
    """Signal-A features per (owner, group, cutoff) from an event table (owner, group, date) of the owner's own
    tender procedures. Only events strictly before the cutoff count. Also returns the label helpers: months to
    the first event at or after the cutoff (NaN if none)."""
    ev = events.dropna(subset=["date"]).sort_values("date")
    by = {k: g.date.values.astype("datetime64[D]") for k, g in ev.groupby(["owner", "group"])}
    byo = {k: g.date.values.astype("datetime64[D]") for k, g in ev.groupby("owner")}
    c = rows[date_col].values.astype("datetime64[D]")
    o, gr = rows[owner_col].to_numpy(), rows["group"].to_numpy()
    out = {k: np.full(len(rows), np.nan, dtype="float32") for k in
           ("A_calls_1y", "A_calls_3y", "A_months_since_call", "A_median_gap", "A_buyer_calls_1y", "A_buyer_calls_3y",
            "next_m")}
    idx = pd.Series(np.arange(len(rows))).groupby([o, gr]).indices
    D = np.timedelta64
    for (ow, g), ii in idx.items():
        d = by.get((ow, g))
        bo = byo.get(ow)
        cc = c[ii]
        if bo is not None:
            out["A_buyer_calls_1y"][ii] = np.searchsorted(bo, cc) - np.searchsorted(bo, cc - D(365, "D"))
            out["A_buyer_calls_3y"][ii] = np.searchsorted(bo, cc) - np.searchsorted(bo, cc - D(1096, "D"))
        else:
            out["A_buyer_calls_1y"][ii] = out["A_buyer_calls_3y"][ii] = 0
        if d is None:
            out["A_calls_1y"][ii] = out["A_calls_3y"][ii] = 0
            continue
        hi = np.searchsorted(d, cc)                      # events before cutoff: d[:hi]
        out["A_calls_1y"][ii] = hi - np.searchsorted(d, cc - D(365, "D"))
        out["A_calls_3y"][ii] = hi - np.searchsorted(d, cc - D(1096, "D"))
        has = hi > 0
        last = np.where(has, d[np.maximum(hi - 1, 0)], np.datetime64("NaT"))
        out["A_months_since_call"][ii] = np.where(has, (cc - last).astype("float") / 30.44, np.nan)
        gaps = np.diff(d).astype("float") / 30.44
        # median gap of the events before the cutoff (computed per distinct hi to keep it cheap)
        for h in np.unique(hi[hi >= 3]):
            out["A_median_gap"][ii[hi == h]] = np.median(gaps[:h - 1])
        nxt = np.where(hi < len(d), d[np.minimum(hi, len(d) - 1)], np.datetime64("NaT"))
        out["next_m"][ii] = np.where(hi < len(d), (nxt - cc).astype("float") / 30.44, np.nan)
    for k, v in out.items():
        rows[k] = v
    rows["A_dueness"] = rows.A_months_since_call / rows.A_median_gap
    rows["A_share_group_3y"] = rows.A_calls_3y / rows.A_buyer_calls_3y.replace(0, np.nan)
    rows["A_quiet"] = (rows.A_calls_1y == 0).astype("int8")
    for k in ("A_dueness", "A_share_group_3y"):
        rows[k] = rows[k].replace([np.inf, -np.inf], np.nan).astype("float32")
    return rows


COUNT_COLS = ["A_calls_1y", "A_calls_3y", "A_buyer_calls_1y", "A_buyer_calls_3y"]


def normalize_counts(rows):
    """Scale-free clock: percentile rank of each count within the country's rows of the same group and cutoff year.
    Italian ANAC procedures and Finnish Hilma notices count differently, so raw counts do not transfer."""
    key = [rows["group"].astype(str), rows["cutoff"].dt.year]
    for c in COUNT_COLS:
        rows[c + "_pct"] = rows.groupby(key)[c].rank(pct=True).astype("float32")
    return rows


TRANSFER = ["group", "P_facility", "P_work", "P_log_cost", "P_year", "P_text_len"] + \
           [f"U_{u}" for u in UNITS] + ["R_n_units", "R_required", "R_law_required", "R_any_required"] + \
           [c + "_pct" for c in COUNT_COLS] + ["A_months_since_call", "A_median_gap", "A_dueness", "A_share_group_3y", "A_quiet"]
IT_ONLY = ["IT_nature", "IT_type", "IT_category", "IT_funding", "IT_region", "IT_pnrr", "IT_master", "IT_kind"]
CATS = ["group", "P_facility", "P_work", "IT_nature", "IT_type", "IT_category", "IT_funding", "IT_region", "IT_kind"]
FAMILIES = {"P": [c for c in TRANSFER if c.startswith("P_")] + ["group"], "U": [c for c in TRANSFER if c.startswith("U_")],
            "R": [c for c in TRANSFER if c.startswith("R_")], "A": [c for c in TRANSFER if c.startswith("A_")],
            "IT": IT_ONLY}
