# Italy: healthcare investment project data and links to later medtech procurement

Research date: 28 Nov 2026. Live checks were made against opencup.gov.it, the ANAC CKAN API (dati.anticorruzione.it/opendata/api/3/action/...), and opencoesione.gov.it. I downloaded no bulk files (OpenCUP is 3.3 GB). Counts that would need the bulk data are listed as gaps.

## 1. National OpenCUP bulk data: location, format, size, health classification, counts

### Takeaway
The 404 happened because the portal was restructured. National bulk data now sits under "Accesso agli open data". One national ZIP (OpendataComplessivo.zip, 3,271 MB) covers every CUP generated since 2003. There are also five macro-area ZIPs in CSV and XML. A REST API on api.sogei.it returns single CUPs, or all CUPs for one owner's tax code. In the CUP classification, health works are Settore 05 "Opere e infrastrutture sociali", Sottosettore 30 "Sanitarie". The relevant categories are 111 hospitals, 130 hygiene/prophylaxis structures, 150 other territorial health facilities, 153 RSA and 999 other health buildings. Equipment purchases are Natura 01 "Acquisto di beni".

### Cited Findings
- The OpenCUP home page links "Accesso agli open data": https://www.opencup.gov.it/portale/web/opencup/accesso-agli-open-data. It has detail pages for Complessivo, Nord-Ovest, Nord-Est, Centro, Sud and Isole, plus "Elenco CUP revocati e cancellati" and "Le API di OpenCUP". Data is licensed CC-BY 4.0 and "Aggiornati al 15/11/26". The dataset covers all CUPs generated since 2003. — [OpenCUP home](https://www.opencup.gov.it/)
- National file: **OpendataComplessivo.zip**, 3,271 MB, at https://www.opencup.gov.it/portale/documents/21195/299152/OpendataComplessivo.zip/e2ed40f1-54ef-9a36-6d49-a1349175e500. Uploaded 23/11/2026, data as of 2026-11-15. The page describes it as "l'elenco complessivo dei CUP". It gives no record count and no field list. — [Dettaglio OpenData Complessivo](https://www.opencup.gov.it/portale/web/opencup/dettaglio-opendata-complessivo)
- Example macro-area files (Isole = Sicilia + Sardegna): OpendataCsvIsole.zip is 336 MB (https://www.opencup.gov.it/portale/documents/21195/299152/OpendataCsvIsole.zip/bb7d6c36-7354-93a0-3788-6f3da8fb4a32) and OpendataXmlIsole.zip is 596 MB. Uploaded 20/11/2026, data as of 2026-11-15. — [Dettaglio OpenData Isole](https://www.opencup.gov.it/portale/web/opencup/dettaglio-opendata-isole)
- The upload dates (20–23 Nov 2026, data to 15 Nov) and the RSS feed suggest the files are refreshed about monthly. The portal itself states no frequency. Comune di Matera's derived OpenCUP extract is updated weekly. — [OpenCUP home](https://www.opencup.gov.it/); [Comune di Matera OpenCup](https://dati.comune.matera.it/ja/dataset/opencup-comune-di-matera)
- The REST API base is `https://api.sogei.it/rgs/opencup/o/extServiceApi/v1/opendataes/`. Endpoints are `cup/{CUP}` (e.g. cup/J48C14000270006) and `soggettotitolare/{partita IVA}`. Output is JSON by default, or HTML with `?flag_json=false`. The page says interoperability access needs registration through "contattaci", and documents no rate limits or field list. — [Le API di OpenCUP](https://www.opencup.gov.it/portale/web/opencup/le-api-di-opencup)
- The portal was relaunched in Feb 2024 with public APIs and bulk download. — [open.gov.it DIPE scheda (2026)](https://open.gov.it/sites/default/files/media/documents/2026-07/DIPE_Scheda%20rendicontazione%20impegno%20Trasformativo.pdf) (seen as a search snippet only)
- CUP classification codes, from an official avviso annex:
  - Natura codes: 01 Acquisto di beni (tipologia 00 Nuova fornitura); 02 Acquisto o realizzazione di servizi; 03 Realizzazione di lavori pubblici (opere ed impiantistica).
  - Works tipologie: 01 nuova realizzazione, 03 recupero, 04 ristrutturazione, 05 restauro, 07 manutenzione straordinaria, 51–57 completamenti, 58 ampliamento.
  - Settore 05 "Opere e Infrastrutture sociali" → Sottosettore **30 "Sanitarie"** → Categorie **111 strutture ospedaliere**, **130 altre strutture per l'igiene la profilassi e la tutela della salute**, **150 altri presidi sanitari territoriali**, **153 residenze sanitarie assistenziali**, **999 altre opere di edilizia sanitaria**.
  - Settore 05 → 08 Sociali e scolastiche → 081 "Edilizia sociale, culturale e assistenziale" may also hold some elderly-care and social facilities.
  - Settore 10 (Servizi per la PA) → 93 → 004 "servizi sanitari" and 002 "servizi assistenziali agli anziani".
  - Source: [Allegato 1 – Interventi ammissibili classificazione CUP (politichecoesione.governo.it, 2022)](https://politichecoesione.governo.it/media/5rtc01lk/allegato-1_interventi-ammissibili_classificazione-cup-2.pdf)
- DIPE says the full classification tables are available inside the CUP application or from the help desk, and the classification chosen when requesting a CUP is partly user-chosen. — [Le classificazioni del sistema CUP (DIPE)](https://www.programmazioneeconomica.gov.it/media/enyj0d3z/le-classificazioni-del-sistema-cup.pdf)
- OpenCoesione republishes the CUP classification per project as CUP_COD_NATURA, CUP_DESCR_NATURA, CUP_COD_TIPOLOGIA, CUP_COD_SETTORE, CUP_COD_SOTTOSETTORE and CUP_COD_CATEGORIA, with matching DESCR fields. This confirms these are the standard CUP attributes. — [OpenCoesione metadati_progetti_tracciato_esteso.xlsx](https://opencoesione.gov.it/media/opendata/metadati_progetti_tracciato_esteso.xlsx)

### Inferences
- A health-project filter for OpenCUP would be: (SETTORE=05 and SOTTOSETTORE=30) for buildings, OR (NATURA=01 and the owning entity is an ASL/AO/IRCCS or a Region health department, or the description matches apparecch*|TAC|risonanz|angiograf|acceleratore|mammograf) for equipment CUPs. Equipment CUPs carry no health sector code of their own, and can also be classed under services or ICT sectors. The equipment arm therefore has to be found through the owner's tax code and keywords, not the sector code alone.
- "Large equipment replacement" projects (PNRR M6C2 1.1.2) are equipment-purchase CUPs (Natura 01). They are often registered separately from the works CUP of the department that hosts them.

### Gaps
- Counts of health CUPs (SOTTOSETTORE 30) by ANNO_DECISIONE and by Natura need the 3.3 GB ZIP, which I did not download. A good proxy is the Isole CSV (336 MB). The exact column names in the 2026 files are also unconfirmed. The brief's names (DESCRIZIONE_INTERVENTO, ANNO_DECISIONE, COSTO_PROGETTO, CUP_MASTER etc.) come from the Sicilia copy and are not re-checked here.
- I found no official, complete published list of Categoria codes beyond the annex above. Dedicated equipment categories inside sottosettore 30, if any, are unconfirmed.

## 2. OpenCoesione: project-level timelines and procedural phases

### Takeaway
OpenCoesione is the best open source of phase-level planned vs. actual dates (feasibility study, preliminary/definitive/executive design, tender award, execution, testing) for projects that cohesion funds co-finance, with CUP classification attached. It does not cover PNRR projects. Health is not a separate theme: it is merged into "Inclusione sociale e salute".

### Cited Findings
- Bulk data is at https://opencoesione.gov.it/it/opendata/: progetti_esteso.zip (257.1 MB, CSV) or progetti_esteso.parquet (251.7 MB), all cycles 2000–2027. There are per-cycle files (2021-2027: 18.0 MB) and per-region and per-theme files (/it/opendata/temi/progetti_esteso_<THEME>.zip). The "Inclusione sociale e salute" theme file is 16.4 MB. Data is updated every two months, published about 3 months after the reference date. The latest is Nov 2026, with data to 31/08/2026. CC-BY 4.0. Health programmes include "PN FESR FSE+ Equità nella salute" (2021-27) and "PSC Ministero Salute" (FSC 2014-20). An API is documented at /it/api-opencoesione/. — [OpenCoesione open data](https://opencoesione.gov.it/it/opendata/)
- Fields from the extended layout metadata:
  - Phase dates: DATA_INIZIO/FINE_PREV/EFF for STUDIO_FATT, PROG_PREL, PROG_DEF, PROG_ESEC, AGG_BANDO (tender award), STIP_ATTRIB (contract signature), ESECUZIONE and COLLAUDO.
  - Project dates: OC_DATA_INIZIO_PROGETTO, OC_DATA_FINE_PROGETTO_PREVISTA, OC_DATA_FINE_PROGETTO_EFFETTIVA.
  - Phase status: OC_COD_FASE_CORRENTE, OC_DESCR_FASE_CORRENTE, OC_STATO_PROCEDURALE, OC_STATO_PROGETTO.
  - Money: TOT_PAGAMENTI, COSTO_REALIZZATO, OC_COSTO_COESIONE, FINANZ_*.
  - Classification and flags: CUP_COD_NATURA/SETTORE/SOTTOSETTORE/CATEGORIA, OC_TEMA_SINTETICO, OC_FLAG_CUP, COD_LOCALE_PROGETTO.
  - Source: [metadati_progetti_tracciato_esteso.xlsx](https://opencoesione.gov.it/media/opendata/metadati_progetti_tracciato_esteso.xlsx)
- The site reported "Found 2,003,066 projects" in its project search (all themes). — [OpenCoesione progetti](https://opencoesione.gov.it/en/dati/progetti/?r=1)

### Inferences
- For lead-time calibration, filter OpenCoesione on CUP_COD_SOTTOSETTORE=30 and Natura=03. Compute DATA_FINE_EFF_PROG_ESEC → DATA_FINE_EFF_AGG_BANDO → DATA_FINE_EFF_ESECUZIONE → DATA_FINE_EFF_COLLAUDO. Those dates can then be joined through the CUP (ANAC `cup` table) to later CIGs with CPV 33* from the same buyer. This is the most direct empirical lead-time source for Italy. It is limited to cohesion-funded health works (FESR/FSC/PSC Salute), which skew toward the South.
- Phase dates are self-reported by monitoring systems, so expect many blanks for small projects.

### Gaps
- The number of health-sector projects (sottosettore 30) in OpenCoesione, and how complete their phase dates are, needs the 16 MB theme file. I did not compute it.
- API endpoint details were not read.

## 3. PNRR / Italia Domani / ReGiS / Agenas: Mission 6 site lists, equipment and buyers

### Takeaway
Italia Domani publishes CUP-level PNRR project files (projects, locations, payments, entities, tenders/CIG, awardees, indicators). These can be filtered to M6C1 (Case/Ospedali di Comunità, COT) and M6C2 (large equipment, antiseismic hospitals). I could not open the portal live: it returned 403 to automated fetches. Large equipment was bought mostly through centralised Consip framework agreements: about 2,756 of 3,133 units via Consip versus 377 via independent tenders. The buyer of record is still the ASL/AO, which issues a derived contract under the framework. Status as of mid-2026: Agenas counts 781 of 1,715 programmed CdC active with at least one service, and 163 of 594 OdC active. Equipment is reported "in line with target".

### Cited Findings
- The Italia Domani open data catalogue (https://www.italiadomani.gov.it/content/sogei-ng/it/it/catalogo-open-data.html; projects file e.g. .../catalogo-open-data/Progetti_del_PNRR.html) contains:
  - Progetti, Localizzazione, Pagamenti, Soggetti, Indicatori target and Indicatori comuni UE.
  - Gare, Aggiudicatari and Subappaltatori. The tender file carries the tender code, the linked project(s), procedure type, amount tendered, and publication and award data.
  - The automated fetch got HTTP 403, so this was not verified live.
  - Sources: [INPS VisitINPS "Dati PNRR disponibili" (2026)](https://www.inps.it/content/dam/inps-site/pdf/dati-analisi-bilanci/attivita-ricerca/visitinps-scholars/2026/Dati_PNRR_disponibili.pdf); [UniPA PNRR page](https://www.unipa.it/Piano-Nazionale-di-Ripresa-e-Resilienza---PNRR-/) (says the list carries CUP)
- Data-quality warning (2023): Libera found many mismatches between Italia Domani and other databases, and only two data releases in 2023. — [Libera "PNRR ai raggi X" vol.2](https://www.libera.it/documenti/schede/pnrr_ai_raggi_x_vol2_def.pdf)
- Some regions publish their own PNRR CUP lists with phase status. Example: Puglia's "Dataset PNRR 2025 Procedurale" lists CUP, nature of the intervention and design/procedural phase. — [dati.puglia.it](https://dati.puglia.it/ckan/dataset/dataset-pnrr-2025-procedurale/resource/6fab62eb-00d1-4957-80b0-9ec11cef0e4d)
- ANAC has PNRR-specific open datasets: `indicatori-pnrrpnc` (8.2 MB CSV, updated 2026-11-03) and `misurepremiali-pnrrpnc`. The CIG register carries FLAG_PNRR_PNC (field name from the brief, not re-checked). — ANAC CKAN `package_list`/`package_show` (https://dati.anticorruzione.it/opendata/api/3/action/package_show?id=indicatori-pnrrpnc)
- M6C2 1.1.2 "ammodernamento parco tecnologico": the target is at least 3,100 new large machines operational, with resources above €1.1 bn. Milestones are Sept 2023/Sept 2024 (50% replaced) and target M6C2-6 (operational) at Dec 2024. Ministry data: **2,756 units via centralised Consip procedure, 377 via independent tenders (total 3,133)**. — [AIIC 2023 presentation (Niguarda)](https://aiic.it/wp-content/uploads/2023/07/Greta-Puleo.pdf); also [AIIC – A. Scarso](https://aiic.it/wp-content/uploads/2023/07/Antonio-Scarso.pdf). I read these through search snippets, not the full text. The exact attribution between the two PDFs is unverified.
- Consip ran PNRR-funded framework agreements (AQ) for MRI, CT, angiography and radiology. Examples: AQ RM&TC 3 (ID 2533), ID 2784/2785, and ID 2851 AQ Radiologia. Contracts were reported for 108 MRI and 113 angiographs, 385 and 348 radiology units. — [Quotidiano Sanità – 108 RM / 113 angiografi](https://www.quotidianosanita.it/scienza-e-farmaci/consip-disponibili-contratti-per-risonanze-magnetiche-e-angiografi-acquistabili-con-i-fondi-pnrr/); [Quotidiano Sanità – 385 radiologia](https://www.quotidianosanita.it/?p=121710); [Consip ID 2533 award notice](https://www.consip.it/sites/default/files/bandi/documentazione_non_firmata/ID%202533-%20AQ%20RM%26TC%203%20-%20Avviso%20aggiudicazione%20Lotto%201_1.pdf)
- Regions publish lists of operational PNRR equipment with go-live dates. Lombardia has a list as of 30/06/2025. A single entity (one region) reports 380 machines operational at 31/12/2024 (≈€179.8 m). — via search snippet of [Regione Lombardia/area documentale](https://areadocumentale.servizirl.it/) and [GIMBE/Tecnica Ospedaliera 2024](https://rss.gimbe.org/old/20240617_Grandi_apparecchiature_e_stato_di_attuazione_del_PNRR___Tecnicaospedalierait_WEB.pdf) (not opened in full)
- Status mid-2026, from Quotidiano Sanità (10 Jun 2026), which cites AGENAS DM77 monitoring and ReGiS:
  - CdC: 1,715 programmed (originally 3,010), 781 active with at least one service, 66 fully operative.
  - OdC: 594 programmed (originally 1,205), 163 active.
  - COT: above 600.
  - Large equipment: more than 3,100 "in fase di collaudo o operative".
  - Spending: €2.8 bn versus €3.1 bn scheduled. 81.7% of construction sites are in the executive or final phase, and 18.3% have not started.
  - Source: [Quotidiano Sanità "Un primo consuntivo della Misura 6 del Pnrr"](https://www.quotidianosanita.it/uncategorized/un-primo-consuntivo-della-misura-6-del-pnrr/)
- Corte dei conti (Sezioni riunite, May 2026), Mission 6 at March 2026: 39/44 milestones and 45/58 targets met. The revised EU target is at least 1,038 CdC by 30 June 2026 (originally 1,350), and 307 OdC (originally 400). The Sezione centrale controllo gestione called the measures "sostanzialmente in linea". The final M&T deadline is 31 Aug 2026. — [Teleborsa on Corte dei conti, 14 May 2026](https://www.teleborsa.it/News/2026/05/14/pnrr-e-pnc-corte-conti-interventi-sostanzialmente-in-linea-pur-con-alcune-criticita-27.html); [Camera Doc. XIII-bis n.7](https://documenti.camera.it/_dati/leg19/lavori/documentiparlamentari/indiceetesti/013bis/007_RS/INTERO_COM.pdf) (snippet only). The figures conflict with Quotidiano Sanità's (1,715 vs 1,038 CdC). The likely reason is that one counts all programmed sites (including those moved to other funding) and the other counts the EU-binding target.

### Inferences
- PNRR M6 gives a concentrated, well-identified cohort: roughly 1,700 CdC + roughly 600 OdC + roughly 600 COT + roughly 3,100 machines + antiseismic hospital works, all with mandatory CUPs. PNRR rules require the CUP on every CIG. For machines bought via Consip AQ, the ASL's derived contract (its own CIG under the AQ) should carry the equipment CUP. The ANAC `cup` table should therefore link most of them.
- The PNRR equipment programme was largely a stand-alone replacement programme, not equipment for new buildings. CdC/OdC equipment (ultrasound, ECG, small radiology, furniture) is usually inside the works CUP or bought on separate small CIGs. The building→equipment signal is weaker there than for hospital wings.
- The PNRR concluded in 2026, so post-2026 Italian demand will come from art. 20 L.67/1988 health building funds, FSC/PSC, and regional funds. That makes OpenCUP and OpenCoesione more important than Italia Domani for forward prediction.

### Gaps
- I did not see live column names or sizes for the Italia Domani files (403). Also unconfirmed: whether site-level M6C2 equipment lists by machine type exist as open data rather than regional PDFs.
- Agenas DM77 monitoring is reported in aggregates. I found no evidence of a downloadable site-level dataset with CUPs.
- I found no data on "Verso un ospedale sicuro e sostenibile" (antiseismic) site counts in this pass.

## 4. Programmazione triennale lavori / acquisti: a "planned purchase" signal

### Takeaway
The programme record schema is very rich, and it holds an explicit link from equipment purchases to works interventions. Each purchase item has a CUI, CUP, CPV, quantity, year, duration, priority, a delegated central purchaser, and a flag (`acquistoRicompreso`/`cuiCollegato`) saying whether the purchase is included in or linked to a works intervention. These programmes are published on the MIT/SCP portal (serviziocontrattipubblici.it) and in BDNCP. I found **no national bulk open-data download**, and ANAC's CKAN has no programmazione package.

### Cited Findings
- SCP programme schema ("tracciati programmi", Maggioli, 3 Mar 2025):
  - Works intervention: `cui` ('L' + buyer tax code(11) + year(4) + progressive(5)), `cup`, `descrizione` (≤2000), `anno` (year 1/2/3 in which the award procedure starts), `esenteCup`, `cpv`, `priorita`, `tipologia`/`categoria` intervento, `importo*`, and resources by source per year (risorseBilancio1-3, risorseMutuo1-3, ...).
  - Purchase (forniture/servizi): `cui` ('F'/'S' + tax code + year + progressive), `settore` (F/S), `descrizione`, `anno`, `cup`, `cpv`, `quantita`, `priorita`, `lottoFunzionale`, `durataInMesi`, **`acquistoRicompreso`** (purchase included in a works or other programmed item) and **`cuiCollegato`** (CUI of the linked intervention, mandatory when acquistoRicompreso=2), plus `codiceSoggettoDelegato`/`nomeSoggettoDelegato` (AUSA code of the central purchaser or aggregator).
  - Incomplete works records also carry `importoAvanzamento`/`percentualeAvanzamento`.
  - Source: [tracciati_programmi (serviziocontrattipubblici.it)](https://serviziocontrattipubblici.it/media/3ivgbiuk/tracciati_programmi-1.pdf)
- Legal basis: art. 37 D.Lgs. 36/2023. The triennial works and triennial goods/services programmes cover all items needing award procedures, and each item is assigned to the year its award procedure starts. ANAC Delibera 264/2023 (amended by 601/2023) defines the programming data to publish under art. 28. — [SCP FAQ programmi](https://www.serviziocontrattipubblici.it/media/hmfjz3lq/faq_programmi.pdf); [Delibera ANAC 264/2023](https://www.dirittobancario.it/wp-content/uploads/2024/01/Delibera-n.-264-del-20-giugno-2023-modificata-da-Del.-601-19.12.2023.pdf)
- I listed the ANAC CKAN package list live. It has aggiudicatari, aggiudicazioni, avvio-contratto, bandi-cig-*, categorie-opera, centri-di-costo, cig-2007…cig-2025, collaudo, cup, fine-contratto, fonti-finanziamento, indicatori-pnrrpnc, lavorazioni, misurepremiali-pnrrpnc, ocds-appalti-ordinari-2018…2026, partecipanti, pubblicazioni, quadro-economico, smartcig*, sospensioni, stati-avanzamento, stazioni-appaltanti, subappalti and varianti. There is **no programmazione/CUI dataset**, and a search for "programm" returned 0. — [ANAC CKAN package_list](https://dati.anticorruzione.it/opendata/api/3/action/package_list)
- Regions refer users to the SCP portal to consult approved programmes per buyer (no bulk). — [Regione Veneto programmazione](https://www.regione.veneto.it/web/lavori-pubblici/programmazione)

### Inferences
- The programmes are the strongest "intent" signal: an equipment item with a CPV 331*, a planned year and a `cuiCollegato` pointing to a works CUI is almost a label in itself. In practice it would have to be harvested per buyer (about 200 ASL/AO/IRCCS) from the SCP portal or from each buyer's "Amministrazione trasparente" page (PDF/XLSX). The CIG register's CUI_PROGRAMMA field (from the brief) allows checking back from contracts to programme items.

### Gaps
- I found no BDNCP bulk endpoint for programmes. Not checked: whether SCP exposes a public web service or OData. The SCP user manual describes publishing services, not public read access.

## 5. ANAC / BDNCP: completeness of the CIG↔CUP link and tender documents

### Takeaway
The ANAC `cup` dataset (CIG→CUP, "appalti ordinari pubblicati") is current to 2026-11-03 and is now about 199 MB zipped as CSV (the brief said 83 MB, which is out of date). Companion datasets give the lifecycle of works contracts: quadro economico, SAL, collaudo, fonti di finanziamento, sospensioni and varianti. These can date construction completion, the natural trigger for equipment. The cig-YYYY files are monthly zips of about 90–106 MB each for 2025. Tender document texts are not in the open data. The `pubblicazioni` dataset holds publication metadata only (unverified).

### Cited Findings
- From live `package_show` calls on the ANAC CKAN API:
  - `cup`: cup_csv.zip 198,989,490 bytes, cup_json.zip about 300 MB, TTL about 1.36 GB, all modified 2026-11-03. Description: "tutte le informazioni dei CUP, relative agli appalti ordinari pubblicati". URL: https://dati.anticorruzione.it/opendata/download/dataset/cup/filesystem/cup_csv.zip
  - `fonti-finanziamento` CSV is about 192 MB (2026-01-16), with 2026 delta files (20260401-*).
  - `collaudo` CSV is about 47 MB.
  - `quadro-economico` CSV is about 447 MB.
  - `stati-avanzamento` CSV is about 136 MB.
  - `cig-2025` is split into monthly zips, e.g. cig_csv_2025_01.zip 91.9 MB … 2025_04 106.4 MB, modified 2026-01-23.
  - There is no `cig-2026` package yet. 2026 contracts appear in `ocds-appalti-ordinari-2026`.
  - Source: [ANAC CKAN API package_show?id=cup](https://dati.anticorruzione.it/opendata/api/3/action/package_show?id=cup)
- Government PNRR reports list tenders by CIG together with CUP, which supports the join. — [Governo, Allegato I Relazione Parlamento PNRR (Oct 2022)](https://governo.it/sites/governo.it/files/221005_Allegato_I_RelazioneParlamento.pdf)
- Example of hospital equipment tenders carrying CUPs: the Sardinian ATS notice "Attrezzature per reparti ospedalieri specialistici", CUP B72C19000250002. — search result (Sardegna ATS; URL not opened, unverified)

### Inferences
- The link is strong for works (a CUP is mandatory for investment projects under L.3/2003 art.11 and for PNRR) and for PNRR equipment. It is weaker for ordinary-budget current-account equipment purchases and for small SmartCIG awards, which often have no CUP. A typical new-wing workflow is works CUP → works CIG (CPV 45*) → later equipment CIGs, which may carry the same CUP (if equipment is in the project's quadro economico, "somme a disposizione") or a new equipment CUP. Joining only on CUP will miss part of the second group. Add a fallback join on buyer tax code + site + time window, or on CUP_MASTER / CUP_IN_RELAZIONE from OpenCUP.
- The quadro-economico dataset may show whether equipment ("forniture/arredi/attrezzature") is budgeted inside the works project. That is a direct predictor of a follow-on equipment tender. The schema was not inspected.

### Gaps
- I did not measure the share of CIGs with CPV 331*/33100000 that carry a CUP. That needs the cup_csv plus cig files.
- I did not confirm whether full tender documents (bandi, capitolati) are openly available in bulk. They are held on buyer e-procurement platforms (PCP/PAD under the 2024 digitalisation), not on ANAC open data.

## 6. Lead times: decision → design → works tender → completion → equipment

### Takeaway
Hard, health-specific Italian evidence on lead times is scarce in what I could reach. The Agenzia per la Coesione/NUVEC "Rapporto sui tempi di attuazione delle opere pubbliche" (2018 edition) reports a national average of about 4.4 years for public works. More than half of that is "tempi di attraversamento" between phases, and the report breaks durations down by sector and cost class. The best route to a health-specific figure is to compute it from the OpenCoesione phase dates (section 2). PNRR evidence shows a compressed path: equipment approved in 2021–22 was bought via Consip AQ and largely operational by end-2024. CdC/OdC works approved in 2022 were still only partly active in mid-2026, about 4 years later.

### Cited Findings
- Rapporto sui tempi di attuazione (Agenzia per la Coesione / NUVEC-CPT, 2018): it analyses duration by cost class and sector, and the "tempi di attraversamento" between phases. ANCE cites it as saying Italian public works take on average 4.4 years, more than half of it spent between procedural phases. — [Sistema CPT – Analisi e monitoraggio investimenti pubblici 2018](https://finanze.regione.emilia-romagna.it/documenti-di-finanza/sistema-cpt-analisi-e-monitoraggio-investimenti-pubblici-2018.pdf/@@download/file/Sistema%20CPT%20Analisi%20e%20monitoraggio%20investimenti%20pubblici%202018.pdf) (snippet); [ANCE on edilizia sanitaria](https://ance.it/2023/03/investimenti-in-edilizia-sanitaria-ance-assicurare-fondi-per-imprese-contro-caro-materiali-priorita-per-evitare-stop-lavori/?print=pdf)
- ANCE says design shortcomings, disputes and weak administrative capacity slow the art. 20 L.67/1988 health building programme, and the Senate notes long implementation times for health building works. — [ANCE 2023](https://ance.it/2023/03/investimenti-in-edilizia-sanitaria-ance-assicurare-fondi-per-imprese-contro-caro-materiali-priorita-per-evitare-stop-lavori/?print=pdf); [Senato dossier](https://senato.it/service/PDF/PDFServer/DF/437590.pdf) (snippet)
- The PNRR equipment timeline (milestones Sept 2023 / Sept 2024, operational Dec 2024) implies about 2–3 years from financing decision (2021–22) to operational machines, using framework agreements. — [AIIC 2023 presentation](https://aiic.it/wp-content/uploads/2023/07/Greta-Puleo.pdf)
- By June 2026, 18.3% of M6 construction sites had not started, and only 781 of 1,715 CdC had any active service. — [Quotidiano Sanità, 10 Jun 2026](https://www.quotidianosanita.it/uncategorized/un-primo-consuntivo-della-misura-6-del-pnrr/)

### Inferences
- A working prior for Italian hospital wings and new buildings: decision/financing → executive design 1–3 years; → works award 0.5–1 year; → completion 2–5 years. Equipment tenders cluster in the last 6–18 months before handover (collaudo), when the building is nearly finished. The ANAC `collaudo` and `stati-avanzamento` datasets let you time equipment CIGs against SAL % and collaudo dates. This is inference and should be validated empirically.
- Replacement equipment (not tied to buildings) follows a different, shorter path: financing → Consip AQ adhesion within months.

### Gaps
- I could not reach a NUVAP "VISTO" tool page or a recent (post-2018) health-specific timing table. I also did not read the full 2018 Rapporto health figures. UPB Focus 3/2025 on PNRR sanità (https://www.upbilancio.it/wp-content/uploads/2025/05/Focus-3_2025_PNRR_sanita.pdf) returned 403. It probably holds measure-level timing detail.

## 7. Volume: size of a possible training set

### Takeaway
This is an order-of-magnitude estimate, and all of it is inference. There are a few thousand health building projects with CUPs per year nationally. There are on the order of 10^3–10^4 health-building CUPs that can be linked through CIG→CUP to later medtech CIGs over 2010–2026. The PNRR cohort alone adds about 3,000 equipment-replacement projects (mostly Consip derived contracts) and about 2,500 territorial-facility works projects for 2022–2026.

### Cited Findings
- PNRR counts: about 3,133 large machines (2,756 via Consip), 1,715 CdC, 594 OdC, and more than 600 COT. — [AIIC](https://aiic.it/wp-content/uploads/2023/07/Greta-Puleo.pdf); [Quotidiano Sanità](https://www.quotidianosanita.it/uncategorized/un-primo-consuntivo-della-misura-6-del-pnrr/)
- Scale of the source tables: OpenCUP national file 3.3 GB (all CUPs since 2003); ANAC cup_csv 199 MB; OpenCoesione about 2.0 m projects. — sources above

### Inferences
- Positive pairs (health works CUP followed by a CPV 331* CIG from the same buyer within 0–36 months of works award or collaudo) are probably in the low thousands outside PNRR. PNRR equipment CUPs are mostly "equipment-only" projects, useful for the equipment-type label but not for the building→equipment link.

### Gaps
- No computed counts yet. Next step: download OpendataCsvIsole.zip (336 MB) as a pilot, filter SOTTOSETTORE=30, join to cup_csv and cig files on CPV 33*, then extrapolate nationally.
