# Quiet pairs: can data about the institutions find the calls nobody expects?

*28 Nov 2026. Steps 10–13 (now stages in `pipeline/panel.py` and `pipeline/call_model.py`), results in `results/quiet_pairs/`. Guesses are marked **(guess)**.*

A **quiet pair** is a buyer × CPV group with no medtech call in the last 12 months. These are the calls a supplier would not see coming, so they are where early warning is worth most. This note asks who the quiet buyers are, where the model misses them, and whether data about the institutions behind them helps.

## The short answer

- **The misses come from buyers that are silent in all of medtech.**
  - Three quarters of quiet-pair rows belong to buyers with no medtech call in any group for a year. Only 4% of those pairs call within 12 months, and the model ranks them weakly: average precision 0.13, AUC 0.73.
  - When the buyer is still active in other medtech groups, 25% of quiet pairs call and the ranking is easy.
  - **99%** of the quiet-pair calls the model ranks in the bottom half come from fully silent buyers.
- **Institution features from TED help a little, consistently.** I added what the same buyers buy outside medtech, plus their type, and retrained. On fully silent buyers:

  | Test year | AUC | Avg. precision | Precision, top 500 |
  |---|---|---|---|
  | 2025 | 0.734 → 0.756 | 0.132 → 0.141 | 0.196 → 0.215 |
  | 2022 | 0.704 → 0.735 | 0.134 → 0.148 | 0.201 → 0.227 |

  - A placebo (random buyer columns) moves average precision by −0.004, so the gain is real but modest.
  - Across all quiet pairs the gain is smaller: +0.004 and +0.007 average precision.
- **Buyer type is the most useful single piece.** Knowing the buyer is a university hospital, a regional health authority, a central purchasing body and so on, from the name and TED's own legal-type field, gives the largest gain in both years: +0.011 and +0.027 AUC on silent buyers.
- **Building works and equipment maintenance are strong on their own but mostly overlap with what the model knows.**
  - Quiet pairs whose buyer tendered health building works in the last 3 years publish a medtech call 19% of the time, against 8% for the rest. After maintenance tenders the figures are 21% and 8%; after hospital IT, 23% and 9%.
  - Inside the model they add +0.002 to +0.004 average precision in 2025 and about nothing in 2022. Mostly they mark active buyers, which the model already knows.
- **The rare direct signals are the strongest per row, but too rare to move the totals.** Quiet pairs where the buyer has a maintenance contract ending within 12 months publish a call 36% of the time. Where the buyer had an EU-funded building, maintenance or IT notice, it is 42%. Each applies to only 0.2% of rows.
- **The bigger gains need data outside TED.** Procurement plans, installed-equipment registers and funding lists are the institution data that says something new about a silent buyer. They need the buyer matched to an outside register: a naive name match to Eurostat's EU hospital list reaches only 3% of buyers, and 12% with a looser match. The next iteration needs **matching by official identifier** (eForms `buyer-identifier`, from 2024) rather than by name.
- **UK buyers are now out of the whole pipeline.** They left TED after Brexit, so their pairs were trivially "no call" (base rate 0.1%). Step 7 drops them; the main scores moved by less than 0.005 and this study's numbers did not change.

## Who the quiet pairs are (2025 test, 12-month window)

| Group | Share of quiet rows | Call rate | Avg. precision | AUC |
|---|---|---|---|---|
| Buyer silent in all medtech | 76% | 4% | 0.13 | 0.75 |
| Buyer active in other groups | 24% | 25% | 0.43 | 0.69 |
| Last notice of any kind 4–6 years ago | 29% | 3.5% | 0.19 | 0.83 |
| Pair never had a call (only awards or PINs) | 16% | 5% | 0.27 | 0.84 |

By buyer type (read from the name, so "other" is large):
- **Regional health authorities** are ranked best (average precision 0.47).
- **Central purchasing bodies** call least (4%). The model ranks them well, mostly because they are easy to rule out.
- **Municipalities** are ranked worst (0.27).

By country:
- **Italy** has a low quiet-pair call rate (3.5%), probably because regional central purchasers buy for hospitals **(guess)**.
- **Poland** and **Romania** are high (13–15%).

Files: `results/quiet_pairs/profile_*.csv`.

## What I tested (steps 10–13)

| Family | Source | Features |
|---|---|---|
| Buyer type | Buyer name (multilingual keywords) and TED `buyer-legal-type`, `main-activity` | university hospital, hospital, regional authority, central purchaser, municipality, defence or ministry, research |
| Health building works | TED CPV 45215* | calls and awards in 3 years, months since |
| Equipment maintenance | TED CPV 50421* | calls and awards in 2 years, months since, maintenance contracts ending in 12 months |
| Hospital IT | TED CPV 48814* | calls and awards in 2 years, months since |
| EU funds | eForms EU-funds field on the above | notices in 3 years |

59,772 such notices, Nov 2016 to Nov 2026, matched to 24% of the panel's buyers. The full table, with all families, both segments and both test years, is in `results/quiet_pairs/institution_test.csv`.

## Institution data outside TED worth matching next

Ranked by how directly each one says that a call is coming **(guess at the ranking)**:

| Source | What it gives per institution | Access | Notes |
|---|---|---|---|
| **Procurement plans** | | | Planned purchases, the closest thing to a call before the call. Matching is the hard part. |
| → Poland, e-Zamówienia "plany postępowań" | Each buyer's annual plan of procedures | Public search in the bulletin; the API spec shows write endpoints, read access unconfirmed | Poland is our largest quiet-pair country. |
| → Italy, programma triennale acquisti | Each buyer's 3-year goods and services programme (forms G–I) | Sent to ANAC and published on buyers' transparency pages; no bulk dataset confirmed | |
| → Spain, PLACSP | Preliminary market consultations as yearly ZIPs; annual contracting plans | Open data (Atom/XML) | The consultations are a national PIN-like signal not in TED. |
| **Installed equipment registers** | | | Equipment age per hospital, for imaging replacement. |
| → Italy, GRAP | Large equipment per facility (decree of 22 Apr 2014) | A Torino open-data copy exists; national open data not confirmed | |
| → Spain, Catálogo Nacional de Hospitales | High-tech equipment count per hospital (CT, MRI and more) | Annual PDF with a directory | |
| → France, SAE | Imaging equipment and beds per establishment | Open data, DREES bases 707 and 708 | Matched by FINESS id. |
| → Germany, Krankenhausverzeichnis | Beds per hospital | Annual Excel | |
| **Funding lists** | | | Money that must be spent by a date. |
| → Kohesio | EU cohesion projects with named beneficiaries | CSV/XLSX per country | 2021–27 lists are incomplete. |
| → EIB | Hospital loans | Project pages | No bulk export found. |
| → Germany, Krankenhauszukunftsfonds and -transformationsfonds | Funded hospitals | Per Land only | |
| **Hospital registers** | | | Size and type for every hospital. |
| → Eurostat GISCO healthcare services | Hospital location, beds, public or private, specialities | CSV per country | Beds filled only for AT, BG, ES, IT, LT, RO, RS. Names match TED buyers poorly (3% exact, 12% loose). |
| → Poland, RPWDL | Register of healthcare providers | Web register; open API not confirmed | |

The common blocker is linking the institution to the TED buyer. Since 2024, eForms notices carry `buyer-identifier`, a national company or tax number. Most of these registers carry the same kind of number (FINESS and SIRET in France, REGON and NIP in Poland, codice fiscale in Italy). Matching on those numbers is the step to build first.

## Caveats

- Buyer type from names is rough: 37% of quiet rows stay "other". TED's legal-type field covers only buyers that appear in the building, maintenance and IT notices.
- The institution notices are TED only, so national-only building or maintenance tenders are missed.
- Gains under about 0.004 average precision are within placebo noise.
- GISCO data includes phone numbers and e-mails; none were kept or used.

## Sources

- Eurostat GISCO healthcare services: [metadata](https://gisco-services.ec.europa.eu/pub/healthcare/metadata.pdf), [basic services](https://ec.europa.eu/eurostat/web/gisco/geodata/basic-services)
- Italy GRAP: [DM 22 April 2014](https://salute.regione.emilia-romagna.it/siseps/sanita/grap/files/GRAP_DM_22_aprile_2014.pdf/@@download/file/GRAP_DM_22_aprile_2014.pdf), [Torino open data copy](https://aperto.comune.torino.it/km/dataset/apparecchiature-sanitarie)
- Spain: [Catálogo Nacional de Hospitales](https://www.sanidad.gob.es/estadEstudios/estadisticas/sisInfSanSNS/ofertaRecursos/hospitales/introduccion.htm), [PLACSP open data](https://www.hacienda.gob.es/es-ES/GobiernoAbierto/Datos%20Abiertos/Paginas/licitaciones_plataforma_contratacion.aspx), [preliminary market consultations](https://www.hacienda.gob.es/en-GB/GobiernoAbierto/Datos%20Abiertos/Paginas/ConsultasPreliminaresMercado.aspx)
- France SAE: [DREES](https://drees.solidarites-sante.gouv.fr/sources-outils-et-enquetes/00-la-statistique-annuelle-des-etablissements-sae), [SAE 2024 release](https://drees.solidarites-sante.gouv.fr/communique-de-presse-jeux-de-donnees/jeux-de-donnees/sae-2024-mise-disposition-de-la-base)
- Italy programming: [ANAC Delibera 264/2023](https://www.dirittobancario.it/wp-content/uploads/2024/01/Delibera-n.-264-del-20-giugno-2023-modificata-da-Del.-601-19.12.2023.pdf), [programme FAQ](https://www.serviziocontrattipubblici.it/media/hmfjz3lq/faq_programmi.pdf), [ANAC OCDS](https://data.open-contracting.org/en/publication/117)
- Poland: [e-Zamówienia](https://www.gov.pl/web/uzp/platforma-e-zamowienia), [API terms](https://media.ezamowienia.gov.pl/pod/2023/01/Regulamin-korzystania-z-API.pdf), [RPWDL 2.0 project](https://mapadotacji.gov.pl/projekty/1686817/?lang=en)
- Kohesio: [FAQ](https://kohesio.ec.europa.eu/en/faq), [data story](https://data.europa.eu/en/publications/datastories/linking-data-kohesio-platform)
- Germany: [Krankenhausverzeichnis](https://www.statistikportal.de/de/veroeffentlichungen/krankenhausverzeichnis), [KHZF FAQ (Schleswig-Holstein)](https://www.schleswig-holstein.de/DE/landesregierung/themen/gesundheit-verbraucherschutz/gesundheitsversorgung/kh-finanzierung/faq-khzukunfsfonds/faq-khzukunftsfonds_node)
- EIB: [financed projects](https://www.eib.org/en/projects/loans/sectors/)
