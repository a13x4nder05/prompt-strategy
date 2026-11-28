# Methods, standards and prior art: turning a healthcare building project into required equipment and predicted equipment procurements

Scope note: research done 2026-11-28, with about 20 tool calls. Primary documents fetched and read: AusHFG Part F 0680 FF&E Rev 5.0 (NSW), TAHPI iHFG Part Q (2023), an NHS Property Services ADB room data sheet pack (2020), and the XGBoost AFT docs. Other items come from search snippets only and are marked "(snippet)". Items marked "UNVERIFIED" come from background knowledge and were not confirmed this session.

## 1. How medical equipment planning is done in practice (groups, contractor vs client supply, cost share, timing)

### Takeaway
Planners build equipment lists room by room. Room data sheets (RDS) list every FF&E item with a code, quantity and a procurement **group**. The group decides who supplies and installs the item:
- Group 1 items sit in the building contract.
- Group 3 items are bought by the client from the project budget, usually as separate tenders.
- Group 4 items are consumables outside the capital budget.

This group field is the single most useful variable for separating "bundled in the works contract" from "tendered separately". Equipment is bought late in construction, against the construction schedule. Long-lead imaging is ordered roughly 6-10 months before use, and equipment budgets are refined from the RDS at successive cost-plan stages.

### Cited Findings
- **NSW / AusHFG four-group scheme (verbatim, Part F 0680 §01.06):**
  - "Group 1 - items supplied and fixed by the contractor. These are included in the construction contract"
  - "Group 2 - items supplied by the client and fixed by the contractor" (transferred items, or client-bought items handed to the contractor)
  - "Group 3 - items supplied and installed by the client. These include all moveable items ... and major items of electromedical equipment that are purchased from the project budget, but are installed and commissioned by a third party"
  - "Group 4 - consumable items purchased and installed by the client outside the capital budget"

  Source: [AusHFG Part F Rev 5.0, 680 FF&E (PDF)](https://healthfacilityguidelines.com.au/sites/default/files/download/Part%20F,%20Rev%205.0,%20680%20Furniture%20Fittings%20and%20Equippment.pdf)
- **UK ADB equipment group codes** (key on an ADB-generated RDS pack, NHS Property Services Generic Hub, 2020):
  - "1 Contractor supply, has fix/service requirements"
  - "2 Specialist supply, has fix/service requirements"
  - "3 Not fixed, has size implication"
  - "4 Not fixed, no size implication"

  The same pack has a Transfer/Existing key: T Transfer, F Future, E Existing (keep/relocate). Each RDS has a "Schedule of Components by Room" with columns Grp, Description, Code (e.g. HOL020 sharps holder, SMT002 storage trolley, OPH026 slit lamp, TRO267 phlebotomy trolley), Total / Trans / New quantity. Room codes look like C0235-16 (Consulting/Exam, 16 m²) and X0273-16 (Dental Treatment Room). Source: [NHSPS Standard Health Design Standards Appendix I (PDF)](https://www.property.nhs.uk/media/mu5luyza/nhsps-standard-health-design-standards-appendix-i.pdf)
  - Note: the UK ADB groups split on **fixing and space** implications. AusHFG splits on **who supplies and installs**. They are not one-to-one. ADB group 2 ("specialist supply") is the closest match to client- or specialist-procured fixed equipment.
- **TAHPI / iHFG Part Q (2023) uses the same three groups as AusHFG:**
  - Group 1 contractor supplies and fixes
  - Group 2 client supplies, contractor fixes
  - Group 3 client supplies and installs
  - Relocatable items get transfer tags (e.g. "3T").

  Source: [iHFG Part Q Equipment Planning Guidelines (PDF)](https://www.healthfacilityguidelines.com/ViewPDF/ViewIndexPDF/iHFG_part_q_complete)
- **Minimum RDS content (iHFG Part Q §10):** room name, tag, code, size; special requirements; fabric and finishes; furniture and fittings; fixtures and equipment; MEP outlets, each with quantities and outline specs. The RDS is called "the single source of truth". Source: [iHFG Part Q](https://www.healthfacilityguidelines.com/ViewPDF/ViewIndexPDF/iHFG_part_q_complete)
- **Deliverables by project stage (iHFG Part Q §15):**
  - Concept: "High-Level Medical Technology Report"
  - Schematic: preliminary room-by-room equipment schedule, Engineering Data Sheets, RDS/RLS, preliminary budget
  - Design development: revised versions plus **Equipment Tender Specifications**
  - Construction: prepare tender package, invite tenders, evaluate bids, award letters/PO issuance, shop drawings, deliveries, installation, commissioning, training, hand-over

  This places client equipment tenders in the construction phase. Source: [iHFG Part Q](https://www.healthfacilityguidelines.com/ViewPDF/ViewIndexPDF/iHFG_part_q_complete)
- **Procurement method:** Part Q says open tender is "generally preferred" for project equipment. It recommends a two-stage process (shortlist, then RFT) for complex items, and an FF&E contingency of around 3-5%. Source: [iHFG Part Q](https://www.healthfacilityguidelines.com/ViewPDF/ViewIndexPDF/iHFG_part_q_complete)
- **Why NSW advises minimising Group 2:** the contractor keeps coordination and commissioning responsibility, warranties start at handover, and client early-purchase storage problems are avoided. Clients sometimes use Group 2/3 to defer make/model decisions, but "consultants need to know equipment details in the design stage". Source: [AusHFG Part F 0680](https://healthfacilityguidelines.com.au/sites/default/files/download/Part%20F,%20Rev%205.0,%20680%20Furniture%20Fittings%20and%20Equippment.pdf)
  - Implication for labels: the Group 1 vs 3 boundary is a project choice, not a fixed property of the item.
- **Costing stages (AusHFG 0680 §03):**
  - Early budgets use FF&E rates per m² per Health Planning Unit (2002 price base, Cost Plan A/B).
  - "A schedule of all major items of equipment" goes into the budget submission.
  - At Cost Plan C "the equipment budget should be confirmed by means of a detailed [FF&E] list derived from the Room Data Sheets".
  - Items above $250,000 must be identified separately.

  Source: [AusHFG Part F 0680](https://healthfacilityguidelines.com.au/sites/default/files/download/Part%20F,%20Rev%205.0,%20680%20Furniture%20Fittings%20and%20Equippment.pdf)
- **Delivery timing (AusHFG 0680 §02.10):**
  - Items needed for occupation should be "on site some 3 to 4 weeks prior".
  - Group 2 items must be delivered to the contractor before the required date.
  - Warranty on client-supplied items generally starts at delivery.

  Source: [AusHFG Part F 0680](https://healthfacilityguidelines.com.au/sites/default/files/download/Part%20F,%20Rev%205.0,%20680%20Furniture%20Fittings%20and%20Equippment.pdf)
- **Lead times (snippets from US vendor and consultant sources):**
  - 20-40 week lead time on major medical equipment
  - MRI about 40 weeks from order
  - surgical lights and booms 10-12 weeks from PO
  - baseline equipment needs revisited "16-18 months before the new facility opens"
  - operational planning 12-24 months before first cases

  Sources (snippet): [HFM imaging suites](https://www.hfmmagazine.com/articles/4812-equipment-planning-for-imaging-suites), [AORN equipment planning](https://www.aorn.org/outpatient-surgery/article/2006-January-equipment-planning-do-it-right-first-time), [Stryker ASC playbook](https://www.stryker.com/us/en/care-settings/asc/new-build-playbook/phase-3-operational-planning.html), [Hammes](https://www.hammes.com/news-insights/five-critical-operational-considerations-for-the-successful-launch-of-a-new-healthcare-facility)
  - Note: these are mostly US/ASC sources. The numbers vary by modality.
- **Norway:**
  - Sykehusbygg's national standard room catalogue (standardromkatalog) can supply RFP (room function programme) plus equipment lists for up to about 85% of rooms in a hospital project.
  - Oslo University Hospital (Nye Aker / Nye Rikshospitalet) publishes dRofus-printed "RFP og utstyrsliste" per user group (operasjon, bildediagnostikk, dialyse, intensiv, etc.). These show equipment codes and a responsibility field (e.g. RUT, ARK, RIKT).
  - Helse Sør-Øst has a "Rammeverk for utstyrsanskaffelser" for building projects, managed by Sykehusbygg. It separates equipment transferred from existing hospitals from equipment procured before move-in.

  Sources (snippet; HSØ PDF returned 403): [OUS standardromkatalog v2](https://www.oslo-universitetssykehus.no/499017/contentassets/f1cf04d580f24d048a613eb32280e8f5/framtidens-ous/arh-0000-z-sk-0001-standardromkatalog-v2-endelig-1.pdf), [Sykehusbygg standardromkatalogen Feb 2021](https://sstpneakunnskapsbext.blob.core.windows.net/kunnskapsbankenexternal/standardromkatalogen-pr-februar-2021.pdf), [NRH gruppe I bildediagnostikk RFP og utstyrsliste](https://oslo-universitetssykehus.no/4a8491/contentassets/3a2a9600d13c4367849a46da3dc06357/avsluttende-materiale-pulje-1-og-2/nrh/nrh-gruppe-i---bildediagnostikk---rfp-og-utstyrsliste.pdf), [HSØ rammeverk for utstyrsanskaffelser v1.0](https://helse-sorost.fnsp.prep.nhn.no/499ab8/contentassets/570ca30959c6492ab396d4ac0647eff7/byggeprosjekter-i-hso_rammeverk-for-utstyrsanskaffelser-v.1.0.pdf), [Helse Møre og Romsdal hovedprogram utstyr SNR](https://helse-mr.no/4a45a7/siteassets/documents/snr/delutgreiingar-til-koseptfaserapporten-snr/hovedprogram-utstyr-snr.pdf)
- **Equipment share of hospital capex:** no authoritative European figure was found.
  - One 2026 US cost report says specialized medical equipment is 8-12% of total cost: [BSA Design](https://www.bsadesign.com/?p=4698) (snippet).
  - Healthcare Facilities Today says "30-50 percent of the cost of a hospital project relates to medical equipment issues". This is a broad "relates to" claim, not a budget share: [HFT](https://healthcarefacilitiestoday.com/posts/Medical-equipment-planning-key-to-project-success--5923) (snippet).
  - CBRE treats equipment and IT as a separate budget line next to construction: [BDC/CBRE](https://www.bdcnetwork.com/cbre-developing-total-project-budget-healthcare-capital-project?page=0) (snippet).
  - NHS England publishes [Healthcare premises cost guides](https://www.england.nhs.uk/wp-content/uploads/2021/05/Healthcare-premises-cost-guides.pdf) (not opened; may hold equipment allowances).

### Inferences
- The procurement group on each RDS line is close to a ready-made label for "inside the works contract (G1) vs separate client tender (G3, sometimes G2)". A rules engine can emit (item, qty, group) per room. ML then only needs to model *when* and *by whom* the G2/G3 items get tendered, plus deviations from default groups.
- Client tenders for G3 medtech cluster in the construction phase. A reasonable working prior is tender award about 6-12 months before practical completion for long-lead imaging/OR, and 1-6 months before for loose items. This is an inference from the Part Q stage matrix plus the 20-40 week lead times; it needs calibration on TED data.
- The 10-25% capex share in the brief cannot be confirmed from what was fetched. Treat it as a hypothesis and estimate it empirically from TED/national award values per project.

### Gaps
- No primary NHS HBN/HTM text defining groups was retrieved; HBN 00-03 / ADB user guide were not fetched. The ADB key above comes from one consultant-produced pack.
- The DIN 13080 (Germany) and FGI (US) equipment schedules were not checked. My understanding is that FGI publishes requirements, not item lists (UNVERIFIED).
- No European equipment-to-capex share statistic was found.

## 2. Reusable room and equipment reference data, and commercial tools

### Takeaway
The best open seeds for a requirements engine are:
- AusHFG/iHFG standard components and room data sheets (public PDFs on S3, though some are blocked to bots)
- Te Whatu Ora (NZ) exemplar RDS
- Sykehusbygg's standardromkatalog and published dRofus RFP/equipment lists (Norwegian, item-level, real projects)
- ADB-format RDS packs that appear in UK public tender attachments

The ADB itself is licensed software. dRofus is the de-facto Nordic and Australian room/equipment database.

### Cited Findings
- **AusHFG public RDS PDFs exist per standard room** (e.g. RDS_STPP_6, RDS_TRBNL_1_0, RDS_PTB-E-AMB_2 at `aushfg-prod-com-au.s3.amazonaws.com/download/`). They contain FF&E tables with a "Grp" column. Direct fetch returned HTTP 403 for automated clients. Sources: [RDS STPP 6](https://aushfg-prod-com-au.s3.amazonaws.com/download/RDS_STPP_6.pdf), [RDS PTB-E-AMB 2](https://aushfg-prod-com-au.s3.amazonaws.com/download/RDS_PTB-E-AMB_2.pdf)
- **NZ Te Whatu Ora exemplar RDS** list FF&E items by AusHFG code, BIM ID and description, with separate sections for doors, packages and fittings (e.g. waste bin FQCW-016). Sources (snippet): [Facility Design Exemplar Room Data Sheet](https://www.tewhatuora.govt.nz/assets/Our-health-system/Infrastructure-and-investment/Facility-Design-Guidance-Resources/Facility-Design-Exemplar-Room-Data-Sheet.pdf), [Example standard room list](https://tewhatuora.govt.nz/assets/Health-services-and-programmes/Infrastructure-and-Investment/Example-standard-room-list.pdf)
- **Queensland Health dRofus management plan template** defines budget groups one to four with sub-groups. This shows that dRofus carries the group/budget field natively. Source (snippet): [QH dRofus management plan template](https://www.health.qld.gov.au/__data/assets/word_doc/0013/1502230/Queensland-Health-dRofus-management-plan-template.docx)
- **The ADB is DH-developed software with an integral database.**
  - Its 2012 release on gov.uk includes a room coding list and an AutoCAD interface; the page is now withdrawn.
  - NHS England's 2016-era Strategic Business Case says DH has provided the ADB "for over 20 years" and mentions engaging the incumbent supplier.

  Sources (snippet): [gov.uk ADB 2012 release](https://www.gov.uk/government/publications/activity-database-2012-software-release), [NHS England Strategic Business Case](https://www.england.nhs.uk/wp-content/uploads/2019/11/Strategic_Business_Case.pdf)
- **Sykehusbygg bought a "database for room function planning and equipment planning" (dRofus)** via public tender (Mercell notice). Source (snippet): [Mercell notice](https://www.mercell.com/fi-fi/hankinta/55359821/database-for-room-function-planning-and-equipment-planning-drofus-hankinta.aspx)
- **Commercial market intelligence for project leads:**
  - GlobalData's Construction Projects database tracks more than 220,000 projects over $25m, from announcement to completion, and sells a "Project Insight: Healthcare Construction Projects, Europe" report.
  - Blackridge Research sells EU hospital project trackers.
  - Barbour ABI covers UK healthcare project leads.
  - BuildCentral and MedicalConstructionData are US-focused.

  Sources (snippet): [GlobalData Europe healthcare projects](https://www.globaldata.com/store/report/project-insight-healthcare-construction-projects-europe/), [Blackridge EU hospital DB](https://www.blackridgeresearch.com/new-projects-near-me/hospital-building-construction-and-renovation-database/c/european-union-eu), [Barbour ABI healthcare](https://barbour-abi.com/sectors/healthcare/), [BuildCentral hospital leads](https://www.buildcentral.com/?p=12868)

### Inferences
- A practical European seed would combine:
  - standard rooms per department: Sykehusbygg/ADB/AusHFG room codes
  - typical items per room with default group: AusHFG/ADB components, Norwegian dRofus lists
  - a department mix taken from the project's space programme

  Room-level detail is rarely visible in public tender data. A department-level template (e.g. "ED with N resus bays → X monitors, Y ventilators, CT") is the more realistic granularity.

### Gaps
- Not verified this session (UNVERIFIED): what Attainia, Codebook and MEDEQ libraries contain (item catalogues, pricing, room templates), and whether ADB data is downloadable. These come from background knowledge only.
- The licence terms of the AusHFG standard components for reuse were not checked.

## 3. Mapping items to CPV, tender lots and nomenclatures (EMDN/GMDN)

### Takeaway
EMDN is free, hierarchical (based on the Italian CND), and downloadable as PDF/Excel from the European Commission. It is the natural normalisation layer for item names. CPV (33100000 medical equipment tree) is the procurement-side label. No official EMDN↔CPV crosswalk was found, so one has to be built (rules plus text-embedding similarity).

### Cited Findings
- **EMDN structure and availability:**
  - Each code is a category letter, then two digits for group, then digits for type, up to 13 characters.
  - It was built from the Italian CND and first released on 4 May 2021.
  - Updates come through an annual consultation; a 2025 version was released January 2025.
  - The full list downloads in PDF and Excel. A browsable tree is at `webgate.ec.europa.eu/dyna2/emdn/`.

  Sources: [EC EMDN page](https://health.ec.europa.eu/medical-devices-topics-interest/european-medical-devices-nomenclature-emdn_en), [EMDN browser](https://webgate.ec.europa.eu/dyna2/emdn/), [UDI helpdesk EMDN codes](https://webgate.ec.europa.eu/udi-helpdesk/en/other-relevant-information/emdn-codes.html)
- **EMDN in EUDAMED:** manufacturers assign the most granular terminal code. Source: [EC EMDN page](https://health.ec.europa.eu/medical-devices-topics-interest/european-medical-devices-nomenclature-emdn_en)

### Inferences
- EMDN is device-category oriented and covers consumables and IVDs. Capital-equipment planning names ("CT scanner 128-slice", "ceiling pendant") map to EMDN categories such as Z (equipment). The mapping to CPV 331xxxxx (e.g. 33115000 tomography, 33111000 X-ray, 33162000 operating theatre devices, 33192000 hospital furniture) is many-to-many.
  - The CPV codes are from background knowledge (UNVERIFIED in this session). Check them against the CPV 2008 regulation (Reg. 213/2008) on EUR-Lex.
- A suggested build: (1) normalise item text to EMDN using multilingual embeddings plus an LLM, with manual review of the top-k; (2) map EMDN group to CPV group, learned from co-occurrence in TED lot titles and descriptions.

### Gaps
- No EMDN↔CPV or GMDN↔CPV crosswalk was found.
- GMDN licensing was not checked; my understanding is that it is free for basic use but registration-gated (UNVERIFIED).

## 4. Modelling design: rules engine plus ML (XGBoost, survival, text, LLM extraction, entity resolution)

### Takeaway
Use a two-stage design:
- **Rules:** department/room templates produce required items with a default group.
- **ML:** predicts, per (project, CPV group), whether a separate tender appears, who publishes it (hospital vs central purchasing body), and when relative to project milestones.

For timing, use XGBoost `survival:aft`. It handles right-censored projects (still open) and interval-censored labels (tender date known only to the month or quarter) natively.

### Cited Findings
- **XGBoost AFT:**
  - Objective is `survival:aft`; eval metric `aft-nloglik`.
  - Labels are given as `label_lower_bound`/`label_upper_bound` on a DMatrix: equal bounds means uncensored, upper = +inf means right-censored, lower = 0 means left-censored, both finite means interval-censored.
  - `aft_loss_distribution` can be normal, logistic or extreme; `aft_loss_distribution_scale` sets σ.
  - Ranged labels are not supported in the sklearn API, so use `xgboost.train`.

  Source: [XGBoost AFT tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/aft_survival_analysis.html)
- **Text features from TED notices are predictive:** a Natural Language Engineering (2023) paper fine-tuned mBERT on TED call descriptions to predict single-offer calls, foreign awards and price overruns, beating other models on some targets, and released TED-extraction code. Source: [Cambridge NLE paper](https://doi.org/10.1017/S135132492300030X)
- **TED data quality:** an IJACSA 2026 paper predicting EU contract values from TED notes that about 30% of TED records have missing values. Source (snippet): [IJACSA paper PDF](https://thesai.org/Downloads/Volume17No4/Paper_1-EU_Public_Procurement_Contract_Value_Prediction.pdf)
- **Gradient boosting on tabular procurement data is used in practice:** for example, Open Contracting's 2026 Paraguay work classifies MSME-suitable tenders. Source (snippet): [Open Contracting Partnership](https://www.open-contracting.org/2026/09/10/using-ai-to-predict-tenders-suitable-for-micro-small-and-medium-sized-enterprises-in-paraguay/)

### Inferences
- **Design for small-to-medium N** (hundreds of projects, thousands of project×CPV pairs):
  1. Use one pooled XGBoost classifier on (project, CPV-group) rows instead of one model per CPV. Include CPV group as a feature, plus rule-engine outputs (expected qty and value of G2/G3 items for that group), project size (beds, m², capex), project type (new build / extension / refurb), country, buyer type, and whether a central purchasing body exists for that CPV in that region. Buyer-history features: the buyer's share of this CPV group tendered separately in past projects.
  2. Timing: AFT on months from a project anchor (e.g. construction contract award or planned completion) to the first equipment tender in that group. Censor projects that are still running.
  3. Text: multilingual sentence embeddings (multilingual-e5, LaBSE; UNVERIFIED as best choice, not benchmarked here) of project descriptions, reduced to about 16-32 dims via PCA/SVD, or used as k-NN similarity to past projects (kNN-label rate as a feature). Raw 768-dim embeddings will overfit at this N.
  4. LLM extraction: pull departments, beds, OR count, imaging modalities and planned opening date from planning PDFs and works-contract notices into fixed fields that feed the rules engine.
  5. Entity resolution: link buyers by national tax/org ID and cluster hospitals under trusts, regions or central purchasers. Otherwise the "by whom" target is fragmented.
- **Pitfalls:**
  - Temporal leakage: features must be built only from information available at prediction time, such as the works-contract award date.
  - Label noise: absence of a separate tender may mean the item was bundled into works (G1), bought under a framework call-off (often unpublished), or transferred from the old site. Treat negatives as "not observed", and consider positive-unlabeled framing.
  - Central purchasing: tenders appear under a different buyer and are not project-specific.
  - Small N: prefer shallow trees, strong regularisation, grouped CV by buyer.

### Gaps
- No published work found applying AFT/XGBoost to procurement timing after construction.
- No benchmark of multilingual embedding models on procurement text was found this session.

## 5. Evaluation design and prior art (procurement forecasting from capital plans; vendors)

### Takeaway
No academic paper was found that forecasts equipment tenders from hospital construction projects. Prior art is either:
- TED outcome prediction (competition, price, value), or
- commercial lead databases that track construction projects but do not, as far as found, convert them into predicted equipment tenders.

Backtest on completed projects with time-based splits.

### Cited Findings
- TED/ML prior art is outcome-focused: the NLE 2023 mBERT paper, IJACSA 2026 contract-value prediction, and TU Dortmund's Bid2Win/Bid2Save benchmark challenges (lowest bid price; savings classification). Sources: [NLE 2023](https://doi.org/10.1017/S135132492300030X), [Bid2Win](https://dss.lfo.tu-dortmund.de/challenges/bid2win-tender-outcome-prediction-challenge/), [Bid2Save](https://dss.lfo.tu-dortmund.de/challenges/bid2save-savings-prediction-challenge/)
- Construction lead vendors (GlobalData, Blackridge, Barbour ABI, BuildCentral) sell healthcare construction project pipelines with contractor, owner and consultant tables. The pages found do not offer "equipment opportunity" forecasts. Sources (snippet): [GlobalData](https://www.globaldata.com/store/report/project-insight-healthcare-construction-projects-europe/), [Blackridge](https://www.blackridgeresearch.com/new-projects-near-me/hospital-building-construction-and-renovation-database/c/european-union-eu), [Barbour ABI](https://barbour-abi.com/?p=12571)

### Inferences
- **Evaluation protocol:**
  - Rolling-origin backtest: train on projects with works award ≤ T, predict for projects awarded in (T, T+12m], and observe tenders up to T+36m.
  - Group splits by buyer to test generalisation to new hospitals.
- **Metrics:**
  - (a) Required-items recall against ground-truth RDS lists, where available (Norwegian dRofus lists, ADB packs in tenders).
  - (b) Precision@k / recall@k and PR-AUC for predicted CPV groups per project.
  - (c) Timing: MAE in months on uncensored cases, plus C-index or AFT NLL with censoring, and coverage of 80% prediction intervals.
  - (d) Buyer attribution accuracy (hospital vs central).
- **Baselines:**
  - B0: the buyer's historical CPV mix and median lag.
  - B1: national/regional base rates per CPV × project type.
  - B2: the rules engine only (all G2/G3 groups predicted, with median lag).

  The ML model must beat B0 and B1 to be worth keeping.

### Gaps
- Not searched (UNVERIFIED): Dodge/Glenigan-style "procurement forecasting" academic papers, and medtech-specific intelligence vendors such as GlobalData medical devices, Definitive Healthcare (US) or Tenders Electronic Daily analytics firms. Tool budget ran out before checking them.
- No paper found on forecasting future tender publication (as opposed to outcomes).
