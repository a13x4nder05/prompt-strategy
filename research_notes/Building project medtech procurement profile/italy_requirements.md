# Italy: legal and accreditation rules that set the minimum medical equipment per unit type (input for a "building project -> required medtech" engine)

Research date: 28 Nov 2026. Primary texts were downloaded and their text extracted (DPR 14/1/1997, DM 77/2022 GU n.144, DM 70/2015 GU n.127, Intesa CSR 17/2020 on OdC, AGENAS CdC hub guidelines v.05.04.2024, DM 22/4/2014 GRAP, Emilia-Romagna ICU checklist DGR 327/2004, ATS Bergamo RSA manual 2025). The Ministry open-data CSV of large equipment was also downloaded and counted. Anything not read in a primary text is marked **[unverified]**.

## 1. DPR 14 gennaio 1997: unit types covered and the "requisiti minimi tecnologici" for each

### Takeaway
DPR 14/1/1997 is still the national floor for authorisation ("autorizzazione all'esercizio"). It names equipment items for about 15 unit types. Apart from a few explicit "n. 1" items, it gives no quantities: the counting rule is "per sala operatoria", "per gruppo operatorio", "per zona risveglio" or "per unit", never "per posto letto". You can derive the *types* of equipment for a unit from it, but not how many you need for a 10-bed ICU.

### Cited findings
Source for everything in this section: the DPR 14/1/1997 text (GU SO n.37, GU n.42, 20/2/1997), [FNOB copy](https://www.fnob.it/wp-content/uploads/2013/10/dpr_14_1_97.pdf). Mirrors: [Emilia-Romagna](https://territorio.regione.emilia-romagna.it/codice-territorio/da-buttare/semplificazione-edilizia/non-rue/DPR_14_Gennaio_1997_requisitiminimi.pdf/@@download/file) and [certifico](https://www.certifico.com/costruzioni/legislazione-costruzioni/legislazioni-costruzioni-it/d-p-r-14-gennaio-1997).

**Unit types with specific requirements in the DPR:**
- **Outpatient:** ambulatorio generico, medicina di laboratorio, diagnostica per immagini, presidi ambulatoriali di recupero e rieducazione funzionale, centri ambulatoriali di riabilitazione, CSM, consultorio familiare, SerT.
- **Acute inpatient:** pronto soccorso ospedaliero, area di degenza, reparto operatorio, punto nascita/blocco parto, rianimazione e terapia intensiva, medicina nucleare, radioterapia, day hospital, day surgery, gestione farmaci, servizio di sterilizzazione, servizio di disinfezione, servizio mortuario.
- **Residential:** presidi di riabilitazione funzionale (modules of 15-20), centro diurno and day hospital psichiatrico, struttura residenziale psichiatrica, strutture per tossicodipendenti, **RSA**.
- **Not found in the text:** no dedicated section for dialisi/emodialisi (a search for "dialisi" returned nothing), and none for TIN/neonatal intensive care, UTIC, endoscopy or emodinamica. Those come from regional manuals or other acts.

**Equipment lists (paraphrased or short quotes):**
- **Ambulatorio:** equipment "in relazione alla specificità dell'attività", plus a mandatory "carrello per la gestione dell'emergenza".
- **Diagnostica per immagini (radiology using ionising radiation):**
  - three-phase high-voltage generator of at least 30 kW, with control desk;
  - tilting table, preferably remote-controlled, with serigraph, Potter-Bucky and image intensifier;
  - dual-focus rotating-anode X-ray tube;
  - minimum first-aid kit;
  - a portable X-ray unit in inpatient facilities.
  - More complex mono- or multi-specialty diagnostics need equipment "adeguati alla complessità". CT and MRI are not named. The list is technically dated (image intensifier, not flat panel).
- **Pronto soccorso:**
  - rooms: camera calda, locale emergenza, visita, osservazione and others;
  - systems: emergency lighting and a medical gas system;
  - equipment: electrocardiograph, cardiomonitor and defibrillator, CPR equipment, surgical lamp (scialitica);
  - higher ED levels need equipment adequate to their complexity.
- **Area di degenza (any ward):**
  - rooms: 9 m² per bed, at most 4 beds per room, at least 10% single rooms, a bagno assistito, and a dirty utility room with vuotatoio and lavapadelle;
  - systems: nurse call, plus vacuum and oxygen outlets;
  - equipment: an emergency trolley with cardiomonitor, defibrillator and manual ventilation unit; a therapy trolley; a dressing trolley.
- **Reparto operatorio, per sala operatoria:**
  - operating table;
  - anaesthesia machine with gas scavenging, spirometer, O2 monitoring and an automatic ventilator with disconnection alarm;
  - vital-signs monitor;
  - electrosurgical unit;
  - separate surgical and bronchial aspirators;
  - surgical lamp;
  - wall film viewer;
  - instruments for general and specialty surgery.
- **Reparto operatorio, per gruppo operatorio:** refrigerators for drugs and blood products, an image intensifier (amplificatore di brillanza), a defibrillator.
- **Reparto operatorio, recovery area:** oxygen therapy set, cardiomonitor and defibrillator, bronchial aspirator.
- **Reparto operatorio, building systems:**
  - HVAC at 20-24 °C, 40-60% relative humidity, 15 air changes per hour of outside air with no recirculation, and 99.97% filtration;
  - medical gases with anaesthetic-gas scavenging;
  - duplicated pressure-reduction stations for each gas;
  - gas-depletion alarms.
- **Punto nascita / blocco parto:**
  - neonatal area: "n 1 culla per patologia neonatale lieve; n 1 incubatrice";
  - labour/delivery room: bed-head unit with medical gases, convertible labour bed, mobile surgical lamp, cardiotocograph;
  - neonatal island: resuscitation cot with radiant heater, O2 outlet, air outlet or compressor, aspirator;
  - delivery rooms need 6 air changes per hour;
  - an OR is required if the unit has no operating block.
- **Rianimazione e terapia intensiva:**
  - equipment: letto tecnico; anaesthesia machine and ventilator (same specification as the OR); vital-signs monitor; bronchial aspirator; surgical lamp; wall film viewer; drug and blood refrigerators; defibrillator;
  - building: 20-24 °C, 40-60% relative humidity, 6 air changes per hour, medical gases, gas alarms, an isolation room with filter;
  - **no per-bed counts at all.**
- **Medicina nucleare:**
  - equipment: "una gamma camera", monitoring systems, first-aid kit, basic lab equipment if in-vitro testing is done;
  - building: hot lab under negative pressure, controlled radioactive effluent system, absolute filters;
  - organisational: a units with only one gamma camera needs a back-up protocol with another unit.
- **Radioterapia:**
  - equipment: a simulator or dedicated CT/radiology for planning; a collimated-beam unit (telecobalt or linear accelerator); dose and treatment-time equipment; clinical dosimetry equipment;
  - rooms: a bunker;
  - organisational: a unit with only one treatment machine needs a back-up protocol.
- **Day hospital and day surgery:** the day-surgery OR has "gli stessi requisiti indicati per il gruppo operatorio". Also required: lettino tecnico, nurse call, medical gases, anaesthetic scavenging.
- **Sterilizzazione:** steriliser, washer for the material to be sterilised, acid- and alkali-resistant bench with sink.
- **Disinfezione:** "apparecchiature idonee".
- **Rehab outpatient:** generic categories only (assessment devices, exercise equipment, electromedical physical-therapy devices, CPR kit).
- **RSA (residenze sanitarie assistenziali):**
  - size: 20-120 places in nuclei of 10-20;
  - rooms with 1-4 beds and wheelchair access, plus a vuotatoio and lavapadelle room;
  - "attrezzature particolarmente adattate ad ospiti non deambulanti e non autosufficienti (letti, materassi e cuscini antidecubito, etc.)";
  - a gym "con attrezzature per le specifiche attività riabilitative";
  - an ambulatorio-medicheria;
  - no counts.

### Inferences
- DPR 1997 gives a reliable list of *item types* per unit, which can seed an engine's item taxonomy, especially for OR, ICU, ED, delivery suite, radiology, sterilisation and RSA.
- Its counting granularity is room, group or unit, never bed. An engine can use "1 per OR room" for anaesthesia machine, monitor, ESU, surgical lamp, table and 2 aspirators, and "1 per operating block" for image intensifier, defibrillator and refrigerator.
- Per-bed ICU counts have to come from regional accreditation checklists (see section 4).

### Gaps
- No official machine-readable version exists. The text is on normattiva and GU as HTML/PDF only.
- Some regions have since raised these requirements through their own authorisation laws. Whether DPR 1997 has been formally replaced anywhere was not checked region by region.

## 2. DM 77/2022 and PNRR technical documents for Casa della Comunità, Ospedale di Comunità and COT

### Takeaway
DM 77/2022 sets population-based sizing standards, which an engine can use to size a project (beds, staff). Its technology content is limited to one list of five diagnostic devices for the CdC. The AGENAS "Linee di indirizzo ... Case della Comunità hub" (version 05.04.2024) is the most explicit national CdC equipment list. The national OdC rules (Intesa CSR 17/2020) leave the specific equipment to the regions.

### Cited findings
- **DM 23 maggio 2022 n. 77, population standards:** 1 CdC hub per 40,000-50,000 inhabitants; 1 IFoC per 3,000; 1 UCA (1 doctor + 1 nurse) per 100,000; 1 COT per 100,000; "1 Ospedale di Comunità dotato di 20 posti letto ogni 100.000 abitanti" — [GU Serie Generale n.144, 22/6/2022](https://www.gazzettaufficiale.it/eli/gu/2022/06/22/144/sg/pdf) (landing page [here](https://www.gazzettaufficiale.it/eli/id/2022/06/22/22G00085/sg)).
- **DM 77, CdC "Standard tecnologici e strutturali":**
  - booking system linked to the CUP;
  - "Servizi diagnostici finalizzati al monitoraggio della cronicità con strumentazione diagnostica di base (ecografo, elettrocardiografo, retinografo, oct, spirometro)", also via telemedicine;
  - in the service table, "Servizi diagnostici di base" are FORTEMENTE RACCOMANDATO in the hub and FACOLTATIVO in the spoke, and the punto prelievi is OBBLIGATORIO in the hub;
  - for anything not specified it defers to DPR 14/1/1997 — [GU n.144](https://www.gazzettaufficiale.it/eli/gu/2022/06/22/144/sg/pdf).
- **DM 77, COT technology:** transition-tracking systems, health-data systems including telemedicine, software with FSE access, call-recording software, a link to the 116117 centre. Staff: 1 coordinator, 3-5 nurses, 1-2 support staff. No medical devices — [GU n.144](https://www.gazzettaufficiale.it/eli/gu/2022/06/22/144/sg/pdf).
- **DM 77, UCA:** a telemedicine infrastructure plus "strumentazione avanzata di primo livello e di una gamma completa di dispositivi medici portatili (anche diagnostici)". No specific list — [GU n.144](https://www.gazzettaufficiale.it/eli/gu/2022/06/22/144/sg/pdf).
- **DM 77, OdC:**
  - size: 15-20 beds, extendable to at most 2 modules;
  - staff for 20 beds: 7-9 nurses, 4-6 OSS, 1-2 other staff;
  - technology: an integrated clinical record linked to the FSE; "Sistemi di monitoraggio dei pazienti, in loco o in collegamento funzionale, anche attraverso servizi di telemedicina"; equipped rooms for motor and rehab activity;
  - for anything not specified it defers to Intesa CSR 17/2020 — [GU n.144](https://www.gazzettaufficiale.it/eli/gu/2022/06/22/144/sg/pdf).
- **Intesa Stato-Regioni 20/2/2020 (Rep. Atti 17/CSR), OdC:**
  - module of 15-20 beds in 1-2-bed rooms;
  - a lift sized for a bed or stretcher plus one attendant;
  - "I requisiti strutturali e tecnologici specifici ... sono definiti da ciascuna regione". Regions must cover: climate control; "Impianto di erogazione ossigeno stabile o mobile"; nurse call at each bed; "Dotazioni tecnologiche idonee a garantire assistenza ordinaria e in emergenza, compresi dispositivi diagnostici"; "Presidi antidecubito"; mobilisation and transport aids (rails, walkers) — [Intesa text (nurse24 copy)](https://www.nurse24.it/images/allegati/odc-intesa-stato-regioni.pdf).
- **Regional OdC acts** that transpose the Intesa and should hold the specific technological lists (not read in detail):
  - Veneto [DGR 776/2023](https://www.farmindustria.it/app/uploads/2023/07/DGR-776_2023-requisiti-ospedale-di-comunita.pdf);
  - Lombardia [DGR 1435/2023](https://www.farmindustria.it/app/uploads/2023/12/DGR-1435_2023-ospedale-di-comunita.pdf);
  - Abruzzo [DGR 270/2024 allegato 1](https://bura.regione.abruzzo.it/sites/bura.regione.abruzzo.it/files/bollettini/2024-06-03/dgr-270-allegato-1.pdf);
  - Puglia [DGR 1868/2022](https://burp.regione.puglia.it/documents/20135/2000617/DEL_1868_2022.pdf);
  - Sicily [D.A. 69/2026 regional OdC guidelines](https://www.regione.sicilia.it/sites/default/files/2026-02/Allegato%20al%20D.A.%20n.69%20de23%20gennaio%202023%20-%20RS%20Indirizzi%20Regionali%20Ospedale%20di%20Comunita%2013.01.26.pdf).
- **AGENAS "Linee di indirizzo per l'attuazione del modello organizzativo delle Case della Comunità hub" (version 05.04.2024), section 2.2 "Strumentazioni medicali e dispositivi medici"** — [AGENAS CdC hub guidelines (nurse24 copy)](https://nurse24.it/images/allegati/linee_guida_agenas_cdc.pdf):
  - **Mandatory per CdC hub:** an emergency trolley with self-inflating bag, masks and oropharyngeal cannulae, sphygmomanometer, stethoscope, tourniquet, emergency drugs, dressing and suture kit. Where complex manoeuvres are performed, also an ECG/vital-signs monitor, a semi-automatic defibrillator and a pulse oximeter.
  - **Basic kit per ambulatorio:** digital sphygmomanometer, saturimeter, glucometer, scale with height rod and bioimpedance, tape measure, reflex hammer.
  - **"Almeno per piano/contiguità":** a 12-lead electrocardiograph and a monitor-defibrillator.
  - **Every CdC hub must have:** ultrasound scanner, ECG, event recorder, ambulatory BP holter, cardiac holter, retinoscope, dermatoscope, PoCT, OCT, pulse oximeter, spirometer.
  - Devices must integrate with the Piattaforma Nazionale di Telemedicina, the regional telemedicine infrastructures and the FSE.
  - Quantities are "adeguata in termini di tipologia e quantità in relazione alla specificità dell'attività".
- **AGENAS / Politecnico di Milano "Documento di indirizzo per il Metaprogetto dell'Ospedale di Comunità":** published in 2022 as a supplement to the journal *Monitor*, cited by Sicily's D.A. 69/2026. It gives design guidance (rooms and functions) for OdC — [Quotidiano Sanità](https://www.quotidianosanita.it/?p=120077); [Sicily D.A. 69/2026](https://www.regione.sicilia.it/sites/default/files/2026-02/D.A.%20n.69%20del%2023%20gennaio%202026.pdf).
- **Companion COT metaprogetto:** [Mantoan et al., Quaderno COT (Polimi)](https://re.public.polimi.it/retrieve/126f42ed-3679-439c-8966-dee797a6f4a6/Mantoan%20et%20al.%20-%20Quaderno_COT.pdf).
- **ASL-level CdC equipment lists exist**, e.g. ASL 5 Oristano's deliberations for the CdC spoke in Bosa, whose annex lists equipment — [All.2 Delib. 174/2026](https://www.asl5oristano.it/wp-content/uploads/2026/05/All.2-Deliberazione-del-Direttore-Generale-n.-174-del-11.05.2026.pdf).

### Inferences
- For a CdC hub, the engine can emit a deterministic national list: about 11 diagnostic device types, plus an emergency trolley, plus at least one ECG and one monitor-defibrillator per floor, plus a basic kit per consulting room. Quantities scale with consulting rooms and floors, which the building project supplies.
- For an OdC of 20 beds, the national texts imply per bed: an anti-decubitus device, an oxygen outlet or mobile O2, nurse call, a mobilisation aid. Per unit: an emergency trolley with defibrillator and diagnostic devices. Exact items come from the regional DGR.
- The COT is IT and telephony only. There are no medtech items beyond telemedicine.

### Gaps
- The full text of the AGENAS OdC metaprogetto was not retrieved, so it is not confirmed whether it has an "elenco arredi e attrezzature" table. The same applies to any AGENAS CdC-spoke equipment list. **[unverified]**
- The CdC/OdC CONSIP framework lots for PNRR (which may act as de-facto lists) were not checked.

## 3. DM 70/2015 (standard ospedalieri): hospital levels and mandatory services and equipment per level

### Takeaway
DM 70 classifies hospitals and sets catchment areas. It names very little equipment: CT plus ultrasound for level I and II, and CT, MRI and angiography specifications in the stroke and trauma networks. It is useful for deciding *which units* a hospital of a given level must contain, not for counts. A revision of DM 70 is planned through the 2026 "Ddl delega" reform of the SSN but is not in force.

### Cited findings
Source for the hospital levels below: [DM 70/2015, GU n.127, 4/6/2015](https://intranet.unige.it/sites/intranet.unige.it/files/DM_70_2015.pdf). Consolidated text on [Normattiva](https://www.normattiva.it/eli/id/2015/06/04//15G00084/CONSOLIDATED).
- **Presidio di base (80,000-150,000 inhabitants):** a PS, plus Medicina interna, Chirurgia generale, Ortopedia and Anestesia, plus Radiologia, Laboratorio and Emoteca available 24 h, plus OBI beds.
- **I livello / DEA I (150,000-300,000 inhabitants, more than 45,000 appropriate ED visits a year):**
  - specialties: adds Anestesia e Rianimazione, Ostetricia (if birth volumes justify it), Pediatria, Cardiologia with UTIC, Neurologia, Psichiatria, Oncologia, Oculistica, ORL and Urologia;
  - "Radiologia almeno con Tomografia assiale computerizzata (T.A.C.) ed Ecografia", Laboratorio and Immunotrasfusionale, 24 h;
  - OBI beds and subintensive beds.
- **II livello / DEA II (600,000-1,200,000 inhabitants, more than 70,000 ED visits a year):** adds 24-hour interventional emodinamica, neurosurgery, cardiac surgery with cardiac-surgery ICU, vascular, thoracic, maxillofacial and plastic surgery, high-complexity endoscopy, interventional bronchoscopy, interventional radiology, paediatric and neonatal ICU, and nuclear medicine.
- **Bed standard:** at most 3.7 beds per 1,000 inhabitants, of which 0.7 are rehab and long-stay — [DM 70](https://intranet.unige.it/sites/intranet.unige.it/files/DM_70_2015.pdf).
- **Catchment table per discipline** (millions of inhabitants, max and min), e.g. Terapia intensiva 0.3/0.15; TIN 1.2/0.6; Emodinamica 0.6/0.3 — [DM 70](https://intranet.unige.it/sites/intranet.unige.it/files/DM_70_2015.pdf).
- **Network standards that name equipment:**
  - Stroke Unit I: "almeno un posto letto con monitoraggio continuo"; 24-hour CT/angio-CT of at least 16 slices and/or MRI/DWI; neurosonology, TSA ecodoppler, echocardiography.
  - Stroke Unit II (at least 500 cases a year): 24-hour neuroradiology with a 64-slice CT; 1.5 T MRI with DWI, PWI and angio-MRI; 24-hour digital C-arm angiography with flat panel.
  - CTS trauma centre: an emergency room with on-site X-ray and ultrasound, CT and interventional angiography "nelle immediate adiacenze", 24-hour ORs.
  - Source: [DM 70](https://intranet.unige.it/sites/intranet.unige.it/files/DM_70_2015.pdf).
- **Presidi in zone disagiate:** "un reparto di 20 posti letto di medicina generale", day/week surgery, an ED, teleradiology, an emoteca — [DM 70](https://intranet.unige.it/sites/intranet.unige.it/files/DM_70_2015.pdf).
- **Revision status:** a Ddl delega for SSN reform (A.S. 1825) was approved by the Council of Ministers on 12/1/2026. It provides for revising the DM 70 and DM 77 standards and introducing new hospital categories. The Regions asked for it to be withdrawn. No new DM 70 is in force — [Quotidiano Sanità](https://www.quotidianosanita.it/?p=151085); [Avvenire](https://www.avvenire.it/vita-e-cura/ospedali-di-eccellenza-e-assistenza-sul-territorio-si-avvia-la-riforma-schillaci_103206); [Quotidiano Sanità on 3rd-level/elective hospitals](https://www.quotidianosanita.it/governo-e-parlamento/pronta-la-riforma-del-servizio-sanitario-nazionale-nascono-gli-ospedali-di-terzo-livello-e-quelli-elettivi-senza-pronto-soccorso-riordino-disciplina-per-medici-di-famiglia-e-pediatri/).
- **ICU bed ratio [unverified, from background knowledge, not fetched]:** DL 34/2020 art. 2 (conv. L. 77/2020) required regional plans bringing ICU beds to 0.14 per 1,000 inhabitants (+3,500 beds) and adding about 4,225 semi-intensive beds. The PNRR/PNC "Piani di riorganizzazione regionale terapia intensiva e subintensiva" are referenced in the [Camera dossier, June 2026](https://www.camera.it/temiap/allegati/2026/06/05/OCD177-9016.pdf).

### Inferences
- An engine can map project type to *required unit set* from DM 70. For example, a "DEA I hospital" implies a CT, an ultrasound, a UTIC, subintensive beds, OBI and an operating block. A "Stroke Unit II" implies a 64-slice CT, a 1.5 T MRI and a flat-panel angiograph.

### Gaps
- DM 70 has no per-bed device counts. Ministerial COVID-era ICU equipment guidance (e.g. the 2020 circulars on ICU and subintensive beds) was not retrieved.

## 4. Regional accreditation manuals: checklists per unit type, specificity, structured data

### Takeaway
Regions publish their own authorisation and accreditation requirements, mostly as PDF annexes to DGRs or DCAs. Some, notably Emilia-Romagna, publish numbered checklists per discipline with explicit per-bed equipment counts. That is the only place found where "a 10-bed ICU needs N ventilators and M pumps" is stated. None was found as structured or open data. They are numbered PDF checklists ("SI/NO/N.A."), which are parseable but not published as datasets.

### Cited findings
- **Emilia-Romagna, Requisiti specifici di accreditamento (DGR 327/2004), checklist "Anestesia, Ter. Intens. Pol. e Mon., Ter. Sem., Ter. Iper."** (52 pages, numbered items, extraction dated 08/03/2018) — [ASSR Emilia-Romagna PDF](https://assr.regione.emilia-romagna.it/accreditamento-strutture-sanitarie/verifiche/cl-rs/Anestesia_TI_IperbaricaRequisitiSpecifici.pdf). For Terapia Intensiva (items 859-903):
  - modules of at least 6 beds, optimum 8, with extra sub-units of 6-8;
  - total area 2.5 times the sum of bed spaces;
  - nurse station with central monitoring;
  - ceiling pendants or beams for equipment;
  - per bed: 12 power sockets in existing units and 16-20 in new design; 2 vacuum, 2 O2 and 2 compressed-air outlets (3 desirable);
  - per bed: high-performance ventilators with ventilation monitoring and humidifier, disconnection alarm, "**+1 di riserva ogni 6/8 pl**";
  - per bed: a technical bed with Trendelenburg and anti-Trendelenburg and anti-decubitus device; a manual ventilation system; "**almeno due pompe siringa e una pompa volumetrica per pl**"; "**una pompa per nutrizione enterale per pl**";
  - per bed: a vital-signs monitor showing at least 4 traces (ECG, NIBP, at least 2 invasive pressure channels, SpO2), with ventilation monitoring (capnometry, volumes, pressure, FiO2), cardiac output "disponibile" and temperature;
  - per unit: an anaesthesia machine; a defibrillator with transcutaneous pacing; a wall film viewer; an endocavitary pacer (available); CPAP systems by case mix and bed count; an X-ray unit (available); renal replacement (available); a bed-patient weighing system; a transport kit (monitor-defibrillator with ECG/NIBP, saturimeter, O2 cylinder, portable ventilator); 1 radiology socket per area;
  - sinks: 1 per 4 beds in existing units, 1 per 2 in new design, 1 per single room;
  - nurse staffing: 1 nurse per 2 beds.
  - The same file has OR, recovery and delivery-suite anaesthesia checklists: anaesthesia machine specifications, vital-signs monitors, defibrillator, neuromuscular-transmission monitor, emogasanalisi availability, a portable ECG/SpO2/BP monitor in recovery.
- **Emilia-Romagna** general requisites were updated by DGR 1943/2017. The discipline-specific checklists still derive from DGR 327/2004 — [search summary of ASSR pages](https://assr.regione.emilia-romagna.it/accreditamento-strutture-sanitarie/requisiti-di-accreditamento/requisiti-specifici/anestesia/@@download/publicationFile/anestesia.pdf) **[DGR 1943/2017 not read directly]**. The 2004 DGR is also at [territorio.regione.emilia-romagna.it](https://territorio.regione.emilia-romagna.it/codice-territorio/da-buttare/semplificazione-edilizia/non-rue/dgr_327_2004.pdf/@@download/file). In 2024 a new sociosanitary accreditation system (DGR on BUR n.257 of 5/8/2024) was approved — [BUR ER allegato 8](https://bur.regione.emilia-romagna.it/area-bollettini/n-257-del-05-08-2024-parte-seconda/approvazione-del-nuovo-sistema-di-accreditamento-sociosanitario-e-disposizioni-transitorie/allegato-8).
- **Other regions** (located but not parsed in detail):
  - Lazio: DCA U0008/2011, Allegato C, has a "Rianimazione e terapia intensiva" section — [Lazio DCA U0008 All. C](https://regione.lazio.it/sites/default/files/documentazione/SAN_DCA_U0008_10_02_2011_Allegato_C.pdf); see also [DCA 469/2017](https://regione.lazio.it/sites/default/files/2023-03/dca-469-17-burl_93-07-11-2017.pdf).
  - Toscana: "Requisiti specifici Ricovero ospedaliero Sezione C" — [Regione Toscana](https://www.regione.toscana.it/documents/10180/70870/Requisiti%20specifici%20Ricovero%20ospedaliero%20Sezione%20C/306305db-a367-4353-a179-51ac6cd7247f).
  - Marche: hospital accreditation manual 16/10/2023 — [Marche Allegato A](https://www.regione.marche.it/portals/0/Salute/Accreditamenti/Modulistica/Allegato%20A%20Manuale%20Ospedaliero%2016-10-2023%20(1).pdf).
  - Campania: BURC 2002 section B — [BURC](https://sito.regione.campania.it/burc/pdf02/burc02_02/SEZIONE%20B%20.pdf).
  - Puglia: Regolamento regionale 3/2005 — [FNOB copy](https://www.fnob.it/wp-content/uploads/2013/11/Puglia_RegolamentoRegionale_13gen05_N_3.pdf).
  - Piemonte: DGR 2012 and Allegato 2/A 2000 — [Piemonte DGR](https://www.regione.piemonte.it/governo/bollettino/abbonati/2012/12/attach/dgr_03565_830_19032012.pdf).
  - Valle d'Aosta — [allegato](https://gestionewww.regione.vda.it/allegato.aspx?pk=115466).
  - Friuli Venezia Giulia — [FVG accreditamento page](https://www.regione.fvg.it/rafvg/cms/RAFVG/salute-sociale/sistema-sociale-sanitario/FOGLIA20/).
- **Lombardia, RSA:** the operating and accreditation requirements are DGR 7435/2001 and DGR X/2569/2014 (vigilanza). ATS Bergamo published a 2025 manual and self-assessment questionnaire based on the regional checklists. It notes that DGR 7435/2001 "richiede la presenza come gas medicali del solo ossigeno", and that a centralised O2 system is mandatory for new accreditations and full renovations from 1/7/2004 (cylinders are allowed for older homes) — [ATS Bergamo manual RSA, ed.1 13/10/2025 rev.1](https://ats-bg.it/system/files/pagina_standard/files/2727/15057/ATSBG-Manuale%20e%20questionario%20RSA%20requisiti%20tecnologici%20e%20strutturali.pdf); [DGR X/2569/2014 (ATS Brescia copy)](https://www.ats-brescia.it/documents/3432658/72166797/DGR+X_2569_VIGILANZA_2014.pdf/2a29e8d0-d4b4-3c87-d34b-f2f3e6d7d05f).
- **Lombardia** publishes a list of accredited facilities — [Regione Lombardia](https://www.regione.lombardia.it/sanita/strutture-sanitarie-e-sociosanitarie/elenco-strutture-sanitarie-accreditate-lombarde).

### Inferences
- The Emilia-Romagna ICU checklist supports a concrete rule set. For a **10-bed new-build ICU** (my arithmetic from the ER rules):
  - 10 ventilators + 2 spare (1 spare per 6-8 beds, rounded up to 2);
  - 10 multiparameter monitors + 1 central station;
  - at least 20 syringe pumps + 10 volumetric pumps + 10 enteral pumps;
  - 10 ICU beds with anti-decubitus devices;
  - 10 manual resuscitators;
  - at least 1 defibrillator with pacing;
  - 1 anaesthesia machine;
  - a CPAP set, an X-ray unit, renal replacement and a pacer that are "disponibile" (may be shared);
  - 1 patient-weighing system;
  - 1 transport kit (transport monitor-defibrillator + portable ventilator);
  - 10 ceiling pendants or beams;
  - 20-30 vacuum/O2/air outlet sets;
  - 5 sinks (1 per 2 beds, new design).
- Regional variation is real: e.g. sink ratios and outlet counts differ, and Lombardia RSA requires only O2. An engine needs a region parameter, with Emilia-Romagna-style checklists as the most quantitative baseline.

### Gaps
- Similar per-bed counts in Lombardia, Veneto, Toscana, Lazio and Campania hospital checklists were not verified within the tool budget.
- No region was found publishing requirements as CSV, JSON or XLSX. **[Absence not proven]**

## 5. RSA (elderly residential care) equipment: national and regional

### Takeaway
At national level only DPR 14/1/1997 (RSA section) applies. It is qualitative: anti-decubitus beds, mattresses and cushions; equipment for non-ambulant guests; a rehab gym; an ambulatorio-medicheria. Regional rules add building items (oxygen, lifts, montalettighe) and sometimes per-bed items. Per-bed counts of lifts or hoists were not found.

### Cited findings
- **DPR 1997 RSA:** 20-120 places in nuclei of 10-20; rooms with 1-4 beds and wheelchair movement; toilets equipped for non-self-sufficiency; vuotatoio and lavapadelle; storage for wheelchairs; "letti, materassi e cuscini antidecubito"; a gym with rehab equipment; a camera ardente — [DPR 14/1/1997](https://www.fnob.it/wp-content/uploads/2013/10/dpr_14_1_97.pdf).
- **Lombardia:**
  - only O2 is required as a medical gas, centralised for new or renovated homes from 1/7/2004;
  - lifts and montalettighe must be certified;
  - the checklist covers fire, electrical, gas and lifting plant — [ATS Bergamo RSA manual](https://ats-bg.it/system/files/pagina_standard/files/2727/15057/ATSBG-Manuale%20e%20questionario%20RSA%20requisiti%20tecnologici%20e%20strutturali.pdf).
  - The fire extinguisher ratio by bed count in the same manual (at least 1 for over 25 and up to 50 beds; 2 for 50-100; 2 per floor, 1 per compartment and 1 per 20 beds above 100) is fire-safety equipment, not medtech.
- **Emilia-Romagna** has a new sociosanitary accreditation system (2024) — [BUR ER 2024 allegato 8](https://bur.regione.emilia-romagna.it/area-bollettini/n-257-del-05-08-2024-parte-seconda/approvazione-del-nuovo-sistema-di-accreditamento-sociosanitario-e-disposizioni-transitorie/allegato-8).

### Inferences
- An RSA template can be built from the DPR: per bed, an articulated bed, an anti-decubitus mattress and cushion, a wheelchair share and nurse call. Per nucleus: a bagno assistito, a bedpan washer and an emergency trolley. Per facility: O2 (central or cylinders), a gym kit, a montalettighe and a defibrillator. The per-bed ratios beyond "1 bed per guest" are engine assumptions, not legal requirements.

### Gaps
- Specific regional RSA counts were not found: hoists per nucleus, the share of articulated beds, a mandatory AED. A defibrillator in RSA may follow regional or PAD-law rules **[unverified]**.

## 6. PNRR M6C2 "grandi apparecchiature": categories, counts and allocation; GRAP under DM 22/4/2014

### Takeaway
PNRR M6C2 investment 1.1.2 (EUR 1.189 bn) replaces at least 3,100 large devices more than 5 years old. The mix was revised in June 2025 and again in November 2025, with a deadline of Q2 2026. Money was split by region by DM 20/1/2022, and regions chose which facilities and devices to replace. GRAP is the NSIS flow for large equipment, with per-device fields. A per-facility extract is **open data** (CSV/XML/JSON, updated daily) but excludes installation or acceptance dates.

### Cited findings
- **Target and counts (camera.it dossier, June 2026):**
  - M6C2-6 target: at least 3,100 large high-tech devices replacing obsolete or out-of-use units "con oltre 5 anni di utilizzo";
  - mix after the 20/6/2025 revision: 333 TAC of 128 slices or more, 178 MRI of 1.5 T or more, 78 linear accelerators, 932 fixed radiology systems, 193 angiographs, 78 gamma cameras, 51 gamma camera/TAC, 34 PET-TAC, 295 mammographs, 928 ultrasound scanners (sum 3,100);
  - after the 27/11/2025 revision, grouped: 290 (MRI, linac, PET/TAC), 655 (angiographs, gamma cameras, gamma camera/TAC, TAC), 2,155 (fixed radiology, mammographs, ultrasound);
  - resources EUR 1,189,155,000 split by region by DM Salute 20/1/2022;
  - status: 2,542 accepted (collaudati) by March 2025 (82%); later reports say more than 100% ordered via CONSIP or own tenders, 96% delivered, 95% accepted — [Camera dei Deputati dossier OCD177-9016 (5/6/2026)](https://www.camera.it/temiap/allegati/2026/06/05/OCD177-9016.pdf).
  - The 2024 version had 340 TAC, 190 MRI and 81 linacs — [Camera dossier 2024](https://www.camera.it/temiap/allegati/2024/07/02/OCD177-7382.pdf) (per search summary).
- **Regional and facility lists:**
  - Piemonte DGR 8-2732 of 26/6/2026 rebudgets M6C2 1.1 big equipment — [Piemonte DGR](https://www.regione.piemonte.it/governo/bollettino/abbonati/2026/26/attach/dgr_02732_1050_26062026.pdf);
  - Umbria publishes its POR with per-intervention Excel-as-PDF tables — [Umbria POR Allegato 2](https://regione.umbria.it/documents/18/26004619/Nuovo+POR+Umbria+luglio+2024+Allegato+2.pdf/f622f080-e1b0-4aae-969f-767fbecdc35d);
  - hospital-level PNRR project lists exist, e.g. [AOUI Verona](https://www.aovr.veneto.it/documents/20182/5959626/I+progetti+PNRR+in+AOUI+-+19082024/86449421-855b-4ccf-8ba7-27321c3a0741).
- **DM 22 aprile 2014 (GRAP flow, NSIS):**
  - the flow is fed by public, accredited private and non-accredited private facilities;
  - **first list (CND codes):** TAC (Z11030601-04, by slice class), RMN (Z11050101-06, by field and type), acceleratori lineari (Z11010101-03), robotic endoscopic surgery systems (Z12020101), TAC/PET (Z11020301), gamma cameras (Z11020101-05), TAC/gamma camera (Z11020201);
  - the list is extendable (art. 6), and mammographs and angiographs appear in the current open data;
  - **5 data dimensions:** A Localizzazione (region, azienda, facility type and code, organisational unit); B Caratteristiche (technology code, RDM device-registry code, manufacturer, model, inventory number, serial number, mobile or fixed, use mode, new or used, adaptation works, decommissioning, upgrade acceptance date and value, plus type-specific fields such as slices, bariatric table, workstations, DICOM 3, injectors, MRI coils and table, robot console features); C Acquisizione (public facilities only); D Attivazione (modes and timing); E Gestione (average availability, maintenance contracts);
  - data must be sent by the deadline tied to the quarter of the acceptance date ("data di collaudo") — [DM 22/4/2014 (Emilia-Romagna copy)](https://salute.regione.emilia-romagna.it/siseps/sanita/grap/files/GRAP_DM_22_aprile_2014.pdf/@@download/file/GRAP_DM_22_aprile_2014.pdf).
  - Regional manuals for facility data entry: [ER GRAP manual, public facilities](https://salute.regione.emilia-romagna.it/siseps/sanita/grap/files/Manuale_utilizzo_Sistema_Apparecchiature_Sanitarie_Pubbliche.pdf/@@download/file/Manuale%20per%20l'utilizzo%20del%20Sistema%20Apparecchiature%20Sanitarie%20-%20Strutture%20Pubbliche%20-%20vers.%205.pdf).
- **Open data ("Apparecchiature Sanitarie"):**
  - IODL 2.0; CSV, XML and JSON; daily updates; last update 28/11/2026; published by DG Dispositivi medici — [dati.salute.gov.it dataset page](https://www.dati.salute.gov.it/it/dataset/apparecchiature-sanitarie);
  - file: [DISPO_GAP_80_20261128.csv](https://www.dati.salute.gov.it/sites/default/files/opendata/DISPO_GAP_80_20261128.csv);
  - columns: codice_regione, regione, codice_azienda_sanitaria_asl, azienda_sanitaria_ASL, codice_struttura, denominazione_struttura, indirizzo_struttura, latitudine, longitudine, tipo_apparecchiatura, cod_classificazione_cnd, descrizione_cnd, num_apparecchiature, num_app_disponibili, caratteristiche;
  - in my download today: 6,994 rows. Summed num_apparecchiature: mammographs 2,362; TAC 2,118; RMN 2,039; angiographs 846; linacs 400; surgical robots 285; gamma cameras 223; PET 204; TC/gamma camera 167;
  - **no installation date, collaudo date or age field** is exposed — [CSV above](https://www.dati.salute.gov.it/sites/default/files/opendata/DISPO_GAP_80_20261128.csv);
  - Torino republishes a provincial extract — [aperto.comune.torino.it](https://aperto.comune.torino.it/km/dataset/apparecchiature-sanitarie).
  - Full GRAP data (with dates, acquisition and maintenance) is reachable only by authenticated users through the Ministry platform — [ER GRAP guidance per search summary](https://salute.regione.emilia-romagna.it/siseps/sanita/grap/files/Istruzioni_registrazione_online_strutture_private.pdf).

### Inferences
- Open GRAP data supports mapping a facility's installed CT, MRI, angio, linac, mammography, PET and robot fleet by type and slice or field class, geocoded. Age-based replacement needs cannot be inferred from it directly. Proxies: the PNRR 5-year rule, CND class (e.g. TAC under 16 slices or RMN of 0.5 T or less are likely obsolete), or regional HTA reports.
- Ultrasound scanners and fixed radiology systems (about 60% of the PNRR units) are *not* in the open GRAP dataset.

### Gaps
- The DM 20/1/2022 per-region device allocation tables were not retrieved.
- Whether the 3,100 target was met by the Q2 2026 deadline was not confirmed; the latest data found is 95% accepted.

## 7. Ministry of Health NSIS data on installed equipment and beds per facility (dati.salute.gov.it)

### Takeaway
Beyond GRAP, dati.salute.gov.it publishes bed counts per hospital and per establishment × discipline (2010-2023) plus registries of ASLs and AOs. Together they give unit sizes (e.g. ICU beds, discipline code 49, per stabilimento) that can drive per-bed equipment counts. **[Columns not verified: the CSV download failed via script.]**

### Cited findings
- Datasets listed in the [dati.salute.gov.it sitemap](https://www.dati.salute.gov.it/sitemap-index.xml), retrieved today:
  - "posti-letto-struttura-ospedaliera" (2010-2019, 2020, 2021, 2022, 2023);
  - "posti-letto-stabilimento-ospedaliero-e-disciplina" (2010-2019, 2020-2023), e.g. [2023](https://www.dati.salute.gov.it/it/dataset/posti-letto-stabilimento-ospedaliero-e-disciplina-2023/);
  - "posti-letto-regione-e-disciplina";
  - "aziende-sanitarie-locali-asl";
  - "aziende-ospedaliere-aziende-ospedaliere-universitarie-e-irccs-pubblici";
  - "utenti-ammessi-strutture-residenziali" (2021, 2022).
- The "Apparecchiature Sanitarie" dataset is described in section 6 — [dataset page](https://www.dati.salute.gov.it/it/dataset/apparecchiature-sanitarie).
- No open dataset of non-"grandi" devices (monitors, ventilators, pumps) per facility was found. The Ministry's "Flusso consistenze" for medical devices is the consumption flow (DM 11/6/2010) and covers purchases, not installed base **[unverified; not fetched]**.

### Inferences
- An engine can join bed counts per stabilimento and discipline with per-bed rules (e.g. the ER ICU rules) to estimate installed-base needs, and use GRAP for the big imaging.

### Gaps
- The exact columns, latest year and STS/HSP code keys of the bed datasets are not confirmed (HSP.12/HSP.13 flows **[unverified]**).
- No open per-facility inventory of medium or small equipment exists that I could find.

## 8. Technical standards and laws that create mandatory procurements (gases, pendants, OR ventilation, shielding)

### Takeaway
DPR 1997 itself mandates several plant items: medical gases in ED, OR, ICU and wards; duplicated pressure-reduction stations; gas-depletion alarms; anaesthetic gas scavenging; OR air at 15 air changes per hour with 99.97% filtration; ICU and delivery rooms at 6 air changes per hour. The technical standards then specify how. UNI EN ISO 7396-1:2019 covers medical gas pipelines; UNI 11100 covers their acceptance and operation; UNI 11425 covers OR ventilation. D.Lgs. 101/2020 governs radiation protection, which drives shielding for CT, angio, linac and nuclear medicine.

### Cited findings
- **DPR 1997 plant requirements** for OR, ICU, delivery and ED (listed in section 1) — [DPR](https://www.fnob.it/wp-content/uploads/2013/10/dpr_14_1_97.pdf).
- **Medical gas standards:** UNI EN ISO 7396-1 (current edition 2019, in force 4/4/2019) covers compressed medical gas and vacuum pipeline systems; UNI 11100 is the guide to acceptance, commissioning, authorisation for use and operational management — [certifico](https://www.certifico.com/impianti/documenti-impianti/337-documenti-impianti-riservati/11451-impianti-di-distribuzione-gas-medicali); [Emilia-Romagna gas medicinali 2011](https://salute.regione.emilia-romagna.it/normativa-e-documentazione/rapporti/archivio/gas_medicinali_2011.pdf).
- **RSA (Lombardia) fire rules** reference DM 18/9/2002 (fire-prevention technical rule for healthcare facilities) for O2 cylinders — [ATS Bergamo manual](https://ats-bg.it/system/files/pagina_standard/files/2727/15057/ATSBG-Manuale%20e%20questionario%20RSA%20requisiti%20tecnologici%20e%20strutturali.pdf).
- **UNI 11425:2011** "Impianto di ventilazione e condizionamento a contaminazione controllata (VCCC) per il blocco operatorio" **[unverified: not retrieved; content from background knowledge]**. It is voluntary unless cited by regional rules or tenders.
- **D.Lgs. 31 luglio 2020 n. 101** (Euratom 2013/59 transposition) covers authorisation of radiological practices, the radiation expert, the medical physics expert, quality controls and the dose-reporting obligations that affect CT and angio procurement **[unverified: not fetched]** — [Normattiva search for D.Lgs 101/2020](https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:decreto.legislativo:2020-07-31;101).

### Inferences
- For any new OR, ICU, ED or delivery project, the engine should add plant-level medtech that the law requires regardless of region:
  - medical gas outlets per bed or room (ER ICU: 2-3 of each gas per bed);
  - area valve units and alarms;
  - duplicated second-stage pressure reducers;
  - an anaesthetic gas scavenging system;
  - OR HVAC with absolute filters;
  - ceiling pendants (a requirement in ER ICU);
  - for imaging rooms, radiation shielding plus the QA phantoms and dosimetry under D.Lgs. 101/2020.

### Gaps
- UNI 11425 and D.Lgs. 101/2020 texts were not retrieved. UNI standards are paywalled and not open.

## 9. Specificity check: can a source give "a 10-bed ICU needs 10 monitors, 10 ventilators, N pumps, 1 defibrillator"?

### Takeaway
Only regional accreditation checklists (Emilia-Romagna confirmed) give per-bed counts. National sources give item types (DPR 1997, AGENAS CdC), unit sets per hospital level (DM 70) or population sizing (DM 77). An engine needs three layers: national item taxonomy, regional quantity rules, and project-supplied room and bed counts.

### Cited findings

| Source | Units covered | Granularity | Counts? | Format |
|---|---|---|---|---|
| [DPR 14/1/1997](https://www.fnob.it/wp-content/uploads/2013/10/dpr_14_1_97.pdf) | about 25 unit types incl. OR, ICU, ED, delivery suite, radiology, nuclear medicine, radiotherapy, DH/DS, sterilisation, RSA | per OR room, per operating block, per recovery area, per unit | only "1 culla, 1 incubatrice", "una gamma camera" | HTML/PDF |
| [DM 77/2022](https://www.gazzettaufficiale.it/eli/gu/2022/06/22/144/sg/pdf) | CdC hub/spoke, OdC, COT, UCA, IFoC, ADI, hospice | per structure, per population | population ratios; 5 named CdC devices | PDF |
| [AGENAS CdC hub 2024](https://nurse24.it/images/allegati/linee_guida_agenas_cdc.pdf) | CdC hub | per hub, per floor, per consulting room | 1 per floor (ECG, monitor-defibrillator); types for the rest | PDF |
| [Intesa 17/CSR 2020](https://www.nurse24.it/images/allegati/odc-intesa-stato-regioni.pdf) | OdC | per module of 15-20 beds | none; deferred to regions | PDF |
| [DM 70/2015](https://intranet.unige.it/sites/intranet.unige.it/files/DM_70_2015.pdf) | hospital levels, ED network, stroke, trauma | per hospital or network node | CT/MRI/angio specifications (16/64 slices, 1.5 T) | PDF/HTML |
| [ER DGR 327/04 ICU checklist](https://assr.regione.emilia-romagna.it/accreditamento-strutture-sanitarie/verifiche/cl-rs/Anestesia_TI_IperbaricaRequisitiSpecifici.pdf) | anaesthesia, ICU, semi-intensive, hyperbaric | **per bed** | yes (ventilator 1 per bed +1 per 6-8; 2 syringe + 1 volumetric + 1 enteral pump per bed; gas outlets, sockets) | PDF numbered checklist |
| [GRAP open data](https://www.dati.salute.gov.it/it/dataset/apparecchiature-sanitarie) | installed big imaging, RT and robots per facility | per device class per facility | installed counts | CSV/JSON/XML (open) |

### Inferences
- **Worked example, 10-bed ICU** (Emilia-Romagna as baseline, DPR 1997 for the rest):
  - per bed: 10 monitors; 10 ventilators + 2 reserve; 20 syringe pumps; 10 volumetric pumps; 10 enteral pumps; 10 ICU beds with anti-decubitus devices; 10 manual resuscitators; about 10 bronchial aspirators (the DPR lists the item without a count, so 1 per bed is an engine assumption);
  - per unit: 1 central monitoring station; at least 1 defibrillator with pacing; 1 anaesthesia machine; 1 drug/blood refrigerator; 1 surgical lamp; 1 transport set (monitor-defibrillator + portable ventilator); 1 weighing system; CPAP, X-ray, CRRT and pacer as available or shared.
  - Items without legal counts (blood-gas analyser, ultrasound, bronchoscope) need clinical or engine defaults.
- **CdC hub:** the engine can list national items directly. Quantities depend on the number of consulting rooms and floors from the building project.
- **OdC and RSA:** national rules give only per-bed types (anti-decubitus, O2, nurse call). Quantities are assumptions or come from the regional DGR.

### Gaps
- Not confirmed whether other regions (Lombardia, Veneto, Toscana, Lazio, Campania) use the same per-bed ICU ratios.
- No per-bed national rule was found for monitors or pumps in subintensive care, ED or OBI.
