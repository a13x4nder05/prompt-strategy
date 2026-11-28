# Nordics (FI, SE, NO, DK): healthcare building projects as leading indicators of medtech equipment procurement

Research date: 2026-11-28. About 20 search/fetch calls. Several primary PDFs (ft.dk, regjeringen.no) returned HTTP 403 to automated fetch, so some figures come from search-result snippets and are marked as such. Items marked **[UNVERIFIED – prior knowledge]** are background I did not confirm with a source in this session.

## Finland: investment plans, borrowing authorisations, project plans, Hilma, concrete hospital projects

### Takeaway
Finland has the most structured central steering signal in the Nordics. The Government's annual borrowing-authorisation (lainanottovaltuus) decisions are published per county with euro amounts, and every investment must sit in a ministry-approved investment plan. I found no consolidated, machine-readable project-level list on vm.fi; project-level detail sits in county council minute PDFs (cloudnc, oncloudos). Hilma has a free, keyed open API (CC BY 4.0), but nothing in the notice data links a construction tender to later equipment tenders, so linkage must be inferred from buyer, location and text.

### Cited Findings
- **2027 borrowing authorisations** (Government decision of 1.4.2026, VM/2026/57). Ten counties got authorisation: Etelä-Pohjanmaa €193.6M, Etelä-Savo €14.2M, Kainuu €60.0M, **Kanta-Häme €618.4M**, Keski-Pohjanmaa €38.0M, **Länsi-Uusimaa €679.0M**, **Pohjanmaa €443.1M**, Pohjois-Karjala €14.0M, Vantaa-Kerava €274.7M, Varsinais-Suomi €290.6M (my sum: about €2.63bn). The release names no projects and links no xlsx project list. — [VM release 1.4.2026](https://vm.fi/-/kymmenelle-hyvinvointialueelle-lainanottovaltuutta-vuodelle-2027); decision: [vm.fi/paatos?decisionId=6020](https://vm.fi/paatos?decisionId=6020)
- **Rules:** loans cover only projects in the county's investment plan, which the Ministry of Social Affairs and Health (STM) and the Ministry of the Interior approve. Each year's authorisation covers only *new* projects starting that year. The 2023–2026 authorisations together allow €3.6bn of long-term loans or equivalent contracts in 2027 or later. The stated aim is to avoid overlapping investments. HUS-yhtymä is covered too. — [VM release 1.4.2026](https://vm.fi/-/kymmenelle-hyvinvointialueelle-lainanottovaltuutta-vuodelle-2027)
- **2026 round:** the Government decided on 8 May 2025 to give seven counties authorisation for 2026. Pirkanmaa got €24.7M. — [valtioneuvosto.fi](https://valtioneuvosto.fi/-/10623/seitsemalle-hyvinvointialueelle-lainanottovaltuutta-vuodelle-2026); search snippet of the [Pirha cloudnc document](https://pirha.cloudnc.fi/download/noname/{11997c96-8dd4-4690-bb32-c0f7651e45e5}/69398). Hub page: [vm.fi/lainanottovaltuudet](https://vm.fi/lainanottovaltuudet)
- **Satakunta:** its investment plan is entirely loan-financed. The plan's loan to be raised in 2026 is €132,894,000 (search snippet). — [sata.cloudnc.fi](https://sata.cloudnc.fi/download/noname/{17761cc7-75e4-46ec-9326-6f0b5ef78eb3}/42341)
- **Pirkanmaa / Uusi Tays:** the approved total budget for the final phase of the Tays renewal programme is **€902M**, tied to the Haahtela index. SRV Rakennus Oy is proposed as project-management contractor for the M and P buildings plus demolition and site works. Pirkanmaa's own-balance-sheet investments for 2027–2030 total €758M. Separately, the Kauppi university sote station project costs €59.63M. A Pirkanmaa statement warns that late equipment procurements can force changes to design and construction (all from search snippets). — [STT: Tays toteutusvaiheeseen](https://www.sttinfo.fi/tiedote/72218598/tays-uudistamisohjelmassa-siirrytaan-toteutusvaiheeseen-kaupin-yliopistollisen-sote-aseman-investoinnista-paatetaan-syksyn-aikana?lang=fi); [STT: Taysin alueen investoinnit etenevät](https://www.sttinfo.fi/tiedote/72255270/taysin-alueen-investoinnit-etenevat-aluehallitus-kasitteli-myos-suunnitelmaa-mielenterveyspalvelujen-vahvistamiseksi?lang=fi); [pirha.cloudnc.fi doc](https://pirha.cloudnc.fi/download/noname/{32c20f33-7184-4671-91f9-dc57d67b1346}/57549)
- **Kanta-Häme "Assi" (Ahveniston sairaala):** handover was brought forward 2.5–3 months, with opening in spring 2026. — [Yle](https://yle.fi/a/74-20110420). Units moved in phases, for example on 9–15.3.2026. — [STT 2026](https://www.sttinfo.fi/tiedote/71861402/assi-sairaalan-kayttoonotto-jatkuu-useita-yksikoita-muuttaa-9-1532026?lang=fi). About **3,000 devices** were moved, against an original estimate of about 2,000, ranging from CT scanners to blood-pressure monitors. All were inventoried, RFID-tagged, inspected, installed and tested. Medical engineering was involved from the design phase. — [STT 28.8.2026](https://www.sttinfo.fi/tiedote/72271685/nain-uusi-sairaala-saatiin-toimimaan-laakintatekniikka-varmisti-onnistuneen-kayttoonoton?lang=fi). A hemodialysis equipment contract for Assi was concluded on 30.4.2026, i.e. **after** opening (search snippet). — [TED 306904-2026](https://ted.europa.eu/en/notice/306904-2026/pdf). Kanta-Häme minute PDFs sit on oncloudos, e.g. [2026393183.PDF](https://kantahameenhva.oncloudos.com/vhp/2026393183.PDF).
- **Hilma API:** the search endpoint is `api.hankintailmoitukset.fi/avp/notices/docs/search` and the field-listing endpoint is `/avp/notices`. Each call returns at most 1,000 notices. — [hansel-oy/hilma R client](https://rdrr.io/github/hansel-oy/hilma/src/R/dl.R). A key is a free "avp-read" subscription from the Azure APIM developer portal (hns-hilma-prod-apim), and the data is CC BY 4.0 (third-party README). — [Apify MCP README](https://apify.com/nectia/finnish-public-tenders-mcp.md). National notice-statistics datasets exist from 2017 onwards. — [b2find 2017](https://b2find.eudat.eu/dataset/51c8ae47-bb73-5f57-9a43-0bf4335aaf9e), [2022](https://b2find.eudat.eu/dataset/d95d6138-7927-5d5e-bb9a-3bca15ccf673). Hilma moved to an eForms-based notice format in autumn 2023. — [valtioneuvosto.fi](https://valtioneuvosto.fi/-/10623/hankinnoista-ilmoittamista-uudistetaan-syksylla-2023). Hilma also added a view of *future/planned* procurements (ennakkoilmoitukset / hankintasuunnitelmat). — [valtioneuvosto.fi](https://valtioneuvosto.fi/-/10623/hilma-avaa-nakyman-tuleviin-hankintoihin)

### Inferences
- The best Finnish pipeline is a hand-built list: VM authorisations (county × year × €) joined to county investment-plan PDFs (the annual budget appendix "investointiohjelma/-suunnitelma"). That gives project names, total cost and start year, but needs PDF parsing per county (21 counties plus HUS).
- The Assi case suggests a large share of equipment is *transferred* from the old hospital rather than bought new. Only part of the device fleet triggers new tenders, and some tenders (such as dialysis) fall around or after opening.
- Linking construction to equipment: the eForms "procurement project" / lot fields and the same buyer ID plus a hospital name in the title (e.g. "Assi", "Tays", "OYS") make fuzzy linkage feasible. I saw no explicit project-ID field shared across notices.

### Gaps
- I did not confirm the Hilma field list (CPV, eForms BT fields, earliest year in the API) from official docs. The developer portal page was not reached.
- I did not retrieve hankesuunnitelma documents with tilaohjelma or irtaimisto budgets for Tays, OYS 2030, Nova, Seinäjoki, KYS, Turku, Jorvi or HUS. Typical Finnish practice is that equipment ("irtain/käyttäjälaitteet") is budgeted outside the building cost, but **[UNVERIFIED]**.
- Background, all **[UNVERIFIED – prior knowledge]**: Jyväskylä Nova opened in 2020; HUS Siltasairaala opened in 2023; OYS 2030 is a multi-phase programme of about €1bn+ through the 2030s. I could not check the Helsinki Ahjo API for HUS-related decisions. HUS is a separate entity, not in Ahjo.

## Sweden: regional investment plans, Kolada/SCB, notice data, big hospital projects

### Takeaway
Swedish regions publish investment budgets with a separate "medicinteknisk utrustning" frame, often with named items, but only as PDFs in board and council papers. Aggregate investment statistics exist (SCB, Kolada/SKR property key figures), but not at project level. Large hospital programmes earmark equipment explicitly; Västerås sets aside roughly 14% of its frame for equipment.

### Cited Findings
- **Region Jönköping** (May 2026, Regionplan och budget 2026–2028): the reinvestment level for medtech equipment is **50,000 kkr (50 MSEK) for 2027**. New medtech equipment by object totals 30,900 kkr, and the total 2027 investment frame proposed is 342.35 MSEK (search snippet). — [diariet.regionjh.se](https://diariet.regionjh.se/diariet/files/08b6c3f3-7546-425e-9e67-ef70c04b1f3f.pdf)
- **Västra Götaland:** in September 2026 the regional board approved **48.5 MSEK** of new medtech equipment at Sahlgrenska University Hospital. — [VGR press release, RS 22 Sept 2026](https://via.tt.se/pressmeddelande/4561765/regionstyrelsen-22-september-2026?lang=sv)
- **Region Kalmar** (June 2026 planning protocol): named medtech items include anaesthesia machines and operating tables at Kalmar, plus general medtech reinvestment. — [regionkalmar.se](https://regionkalmar.se/globalassets/dokument/politik-och-paverkan/demokrati-och-insyn/protokoll/regionstyrelsens-plan--och-budgetberedning/2026-06-02-protokoll-regionstyrelsens-plan--och-budgetberedning-signed.pdf)
- **Region Västerbotten:** the 2026–2029 investment plan was set in December 2025. The regional council approved a forecast total cost of **1.2 bn SEK for NUS Norra** in February 2026. — [RS summary March 2026](https://regionvasterbotten.se/VLL\Filer\Sammanfattning%20regionstyrelsen%20mars%202026.pdf)
- **Region Västmanland, Nytt Akutsjukhus Västerås, etapp 1:** total frame **6,800 MSEK, of which 970 MSEK is equipment (about 14%)**. Patient move-in is preliminarily 2030 (2022 decision basis). — [Genomförande etapp 1, 2022-01-13](https://region1.regionvastmanland.se/contentassets/461d12666b47440d90e8ea35c51f2598/genomforande-av-nytt-akutsjukhus-vasteras-etapp-1_2022-01-13-lagupplost-1.pdf). "Projekt utrustning" is one of six subprojects with about 1 bn SEK budget; equipment must be bought, tested and staff trained before opening, and equipment is replaced about every seven years. — [Region Västmanland newsletter](https://regionvastmanland.se/contentassets/8c25d31b985e403f99853af3374b58b5/nyhetsbrev-december.pdf). Also: [budget appendix 2024–2026](https://region1.regionvastmanland.se/globalassets/regionvastmanland.se/politik/moteshandlingar-2022-2024/regionstyrelsen/moteshandlingar/2023/2023-11-21/bilaga-2-investeringsbudget-2024-och-plan-2025---2026.pdf)
- **Mälarsjukhuset Eskilstuna:** the new acute building costs 2.7 bn SEK, with move-in in 2026. — [SVT](https://www.svt.se/nyheter/lokalt/sormland/folj-med-pa-en-rundtur-i-malarsjukhusets-nya-byggnad-inflytt-2026)
- **NKS (Karolinska):** medtech was procured as a long-term partnership with contracts of up to 20 years (the Philips/Siemens-type MTP model), with a procurement timeline of about 2012–2018. — [Upphandling24](https://upphandling24.se/nks-rustar-genom-upphandling); [Karolinska PDF](https://www.karolinska.se/globalassets/global/4-gamla-kataloger/utveckling-och-innovation/innovationsupphandling_dagensmedicin.pdf)
- **Statistics:** SCB has a table of regions' investments by activity area for 2007–2025, preliminary until August/September. — [SCB InvestLands](https://www.statistikdatabasen.scb.se/goto/sv/ssd/InvestLands). SKR publishes yearly regional property key figures (from Kolada) with investments per region and hospital-level figures; the 2024 edition is the 12th. — [SKR 2024 PDF](https://extra.skr.se/download/18.6858957e196e6e94409306e/1747653761590/Regionernas-fastighetsnyckeltal-avseende-2024.pdf). Total regional property investment was 13.7 bn SEK (2020) and 12.9 bn SEK (2021). — [SKR 2021](https://webbutik.skr.se/download/18.bbb1cad1827012854667b18/1660571563002/Regionernas%20fastighetsnyckeltal%20avseende%202021.pdf)

### Inferences
- Swedish data supports two signals: (a) project-level building frames with explicit equipment sub-budgets (Västerås-type), and (b) annual "MT-utrustning" reinvestment frames, which are steady replacement demand with no link to buildings.
- NKS-type long-term MTP partnerships mean some equipment never shows up as discrete tenders. That is an important confounder.

### Gaps
- I found no source on Nya Östra sjukhuset (Göteborg), Nya Akademiska or Helsingborg equipment procurement timelines.
- Kolada API (api.kolada.se v2/v3) details not verified this session **[UNVERIFIED]**. Kolada has investment KPIs but not project-level data.
- The Swedish national notice database ("annonsdatabaser", registered with Upphandlingsmyndigheten since 2020) and its open-data access are not verified this session.

## Norway: Sykehusbygg, concept phase reports, equipment programmes, Doffin

### Takeaway
Norway is the richest country for *documented* equipment planning. Concept and pre-project phases routinely produce a separate "hovedprogram/delprogram utstyr" (main or sub-programme for equipment), published as board-meeting attachments. Equipment is split into building-related, functional and IT/AV groups, with reuse plans and cost estimates from Sykehusbygg's standard room catalogue. State loans for large hospital projects are set in the national budget, which gives a clean pipeline.

### Cited Findings
- **Early-phase guide:** "Veileder for tidligfasen i sykehusbyggprosjekter" (2023/2024 version, approved by Sykehusbygg's board) sets the documents required for idé, konsept and forprosjekt phases. — [helse-sorost.no PDF](https://helse-sorost.no/4a4fd2/contentassets/3d3a7f68ec4644ae9e0b5495658e989e/veileder-for-tidligfasen-i-sykehusbyggprosjekter-2024.pdf); older 2017 version: [helse-forde.no](https://helse-forde.no/Documents/Sak%20069-2017%20-%20Skriv%2007%20-%20RHF%20sak%2008917%20Vedlegg%201%20-%20Veileder%20for%20tidligfaseplanlegging%20i%20sykehusprosjekter.pdf)
- **Equipment programmes, published examples:**
  - SNR Hospital Nordmøre og Romsdal: "Hovedprogram utstyr". — [helse-mr.no](https://helse-mr.no/4a45a7/siteassets/documents/snr/delutgreiingar-til-koseptfaserapporten-snr/hovedprogram-utstyr-snr.pdf)
  - SUS2023 Stavanger: forprosjekt HPU v1.0 (2019). It estimated equipment cost per m² for some units, with radiation machines dominating, and used Sykehusbygg's standard room catalogue with help from Sykehusbygg advisers. — [helse-stavanger.no](https://helse-stavanger.no/4ac15a/siteassets/seksjon/styret/documents/2019/20.11.2019/sak-90-19-vedlegg-2----hovedprogram-utstyr-forprosjekt-sus2023-hpu-fbe-versjon-1.0_.pdf)
  - UNN Tromsø: "Delprogram Utstyr" (2022), with groups for building-related, functional and IT/AV equipment, plus reuse of existing equipment. — [unn.no](https://unn.no/Documents/Styrem%C3%B8ter%20dokumenter/2022/241022/Sak%2081%20-%20Vedlegg%201.1.c%20Delprogram%20Utstyr.pdf)
  - Sykehuset Innlandet hovedprogram attachments, 2022 and 2025. — [2025](https://www.sykehuset-innlandet.no/494fc8/siteassets/om-oss/styret/2025/2025-03-25/033-2025-vedlegg-07-vedlegg-til-hovedprogram.pdf), [2022](https://sykehuset-innlandet.no/4a2abf/siteassets/styret/2022/2022-ekstraordinart-01/056-2022-vedlegg-01-hovedprogram.pdf)
  - Sykehuset Østfold skisserapport, linking the room programme and equipment principles to the budget frame. — [sykehuset-ostfold.no](https://www.sykehuset-ostfold.no/49eb12/contentassets/994f0648527f46f9895d7a7d86016dde/skisserapport-ssk-8200-z-ra-0004.pdf)
- **Standard room catalogue:** OUS "Standardromkatalog v2". — [oslo-universitetssykehus.no](https://www.oslo-universitetssykehus.no/499017/contentassets/f1cf04d580f24d048a613eb32280e8f5/framtidens-ous/arh-0000-z-sk-0001-standardromkatalog-v2-endelig-1.pdf). Concept reports are also filed with the ministry, e.g. OUS concept report attachment 16. — [regjeringen.no](https://www.regjeringen.no/contentassets/ee64ee99e5ef428990aed343363cbef6/vedlegg-16-konseptrapport-oslo-universitetssykehus-hf.pdf)
- **2026 state budget:** loans for **five new hospital projects** with a combined investment frame of almost 29 bn NOK (about 26 bn NOK in increased loan frames). About 7 bn NOK of loan allocation was set for 2026, of which 580 MNOK is for new projects. Named projects: a new radiation and somatic building at Sykehuset Kalnes (4.3 bn NOK) and Sunnaas building stage 3 (loan frame 551 MNOK). (Search snippets; the page returned 403 to fetch.) — [regjeringen.no Statsbudsjettet 2026](https://www.regjeringen.no/no/aktuelt/regjeringa-foreslar-auka-lanerammer-pa-om-lag-26-milliardar-kroner-for-a-starte-fem-nye-sjukehusprosjekt-i-2026/id3121687/). The 2027 budget (October 2026) includes loans for shelters at Kalnes and Rikshospitalet. — [regjeringen.no 2027](https://www.regjeringen.no/no/aktuelt/regjeringa-styrkjer-arbeid-med-beredskap-i-sjukehusa/id3174118/)

### Inferences
- Norway gives the best training signal per project: equipment programme → cost estimate → state loan approval (budget year) → construction → Doffin equipment tenders. The number of large projects is small, though: roughly 3–6 new loan-financed projects per year.
- Loan financing for large projects is normally up to 70% of cost **[UNVERIFIED – prior knowledge]**.

### Gaps
- **Doffin API:** not verified this session. To my knowledge, the new Doffin (launched 2023, eForms) offers a public notices API through a developer portal **[UNVERIFIED]**.
- I did not extract actual equipment cost figures (NOK) from the equipment programme PDFs. They are a good next step.
- No list of all Sykehusbygg projects per year was retrieved (sykehusbygg.no project overview).

## Denmark: supersygehuse / kvalitetsfondsbyggerier

### Takeaway
Denmark's 16 quality-fund (kvalitetsfond) hospital projects are reported quarterly to Parliament. A fixed share of each project's total frame is reserved for IT, equipment and apparatus, and regions have cut that share in some projects to absorb construction overruns. The programme is ending, with the last openings around 2026–2028, so it offers about 16 rich case studies but little future pipeline.

### Cited Findings
- **Status reports:** the Ministry of the Interior and Health sends a quarterly status report to the Finance and Health Committees. The latest found is Q4 2024. — [ft.dk SUU bilag 259 (2024-25)](https://www.ft.dk/samling/20241/almdel/SUU/bilag/259/3015006.pdf) (403 to fetch; snippets only). Earlier: [Q3 2023](https://ft.dk/samling/20231/almdel/SUU/bilag/348/2890320.pdf), [2024 bilag 83](https://ft.dk/samling/20241/almdel/SUU/bilag/83/2944712.pdf)
- **Equipment share:** a fixed share of the total frame is reserved for IT, equipment and apparatus ("en bestemt andel af totalrammen reserveres til it, udstyr, apparatur mv."). Regions have reduced the IT, equipment and apparatus budget in some projects. — snippets from the [Q4 2024](https://www.ft.dk/samling/20241/almdel/SUU/bilag/259/3015006.pdf) and [Q3 2023](https://ft.dk/samling/20231/almdel/SUU/bilag/348/2890320.pdf) reports. The 2023 accounting instructions for kvalitetsfond grants: [ism.dk DOCX](https://admin.ism.dk/Media/638410075397357137/Regnskabsinstruks%20til%20behandling%20af%20tilskud%20fra%20Kvalitetsfonden%20til%20sygehusbyggeri%202023.DOCX)
- **Delays and overruns:**
  - A 2023 analysis estimated the six first supersygehuse at 9.4 bn DKK over budget, with 5 of 6 delayed. — [Axcelfuture PDF](https://static1.squarespace.com/static/5c8265907d0c91092007f8cf/t/6405c383e80cab0e8e4e48ac/1678099333300/Supersygehuse+har+kostet+9%2C4+mere+end+budgetteret.pdf)
  - An opinion piece (November 2025) cites an 11 bn DKK overrun across six projects and 4–6 year delays. — [Ingeniøren](https://ing.dk/holdning/ministerens-kritik-af-sygehusbyggerier-er-gennemskuelig-teatertorden-budgetter-vil-skride-igen)
  - Hillerød (Nyt Hospital Nordsjælland) is delayed again and 43% more expensive. — [TV2 Kosmopol](https://www.tv2kosmopol.dk/hilleroed/supersygehus-forsinkes-igen-og-bliver-43-procent-dyrere-det-er-en-alvorlig-situation)
  - Køge (Sjællands Universitetshospital): the last patients move in during 2028. — [sn.dk](https://www.sn.dk/art6560311)
  - Nyt OUH Odense: further delay and almost 1 bn DKK more expensive (November 2024). — [Ingeniøren](https://ing.dk/artikel/nyt-supersygehus-i-odense-bliver-yderligere-forsinket-og-naesten-en-milliard-dyrere-region-paatager)
  - Nyt Hospital Bispebjerg has quarterly reports in Region H's agenda system. — [edagsorden.regionh.dk](https://edagsorden.regionh.dk/cms/HtmlPublication-10330/enclosures/5.pdf)

### Inferences
- When construction overruns, regions cut the equipment and apparatus share. A model should treat the equipment budget as *residual* to construction-cost overruns in Denmark.
- Delays of 4–6 years mean the timing of equipment tenders should be modelled relative to the *realised* commissioning date, not the planned one.

### Gaps
- The exact equipment percentage was not confirmed. No Q1–Q3 2025 or 2026 status report was found. The total programme (about 65 bn DKK vs 40+ bn original) comes from press only.

## Legal/accreditation rules specifying required equipment; guidance documents

### Takeaway
I found no Nordic law that prescribes equipment lists per unit type. Equipment content is driven by planning guidance and standard room catalogues (Sykehusbygg, OUS standardromkatalog) and by the radiation and medical-device regimes (which govern safety, not which equipment is required).

### Cited Findings
- Norway: Sykehusbygg early-phase guide plus the standard room catalogue are the de facto equipment-specification standards. — [Veileder 2024](https://helse-sorost.no/4a4fd2/contentassets/3d3a7f68ec4644ae9e0b5495658e989e/veileder-for-tidligfasen-i-sykehusbyggprosjekter-2024.pdf); [OUS standardromkatalog](https://www.oslo-universitetssykehus.no/499017/contentassets/f1cf04d580f24d048a613eb32280e8f5/framtidens-ous/arh-0000-z-sk-0001-standardromkatalog-v2-endelig-1.pdf)
- Finland: Pirkanmaa notes that late equipment procurement can force design and construction changes, so equipment planning is integrated with design. — search snippet, [pirha.cloudnc.fi](https://pirha.cloudnc.fi/download/noname/{32c20f33-7184-4671-91f9-dc57d67b1346}/57549)

### Inferences
- Room-type × standard equipment list (from room catalogues) is the most promising deterministic mapping from space programme to equipment demand.

### Gaps
- Finnish "Sairaalasuunnittelu" guides and the Swedish Program för teknisk standard (PTS) were not verified this session.

## Volumes: projects per year; enough linked examples for ML?

### Takeaway
Large hospital projects (over about €100M) number roughly 2–6 per country per year. That is enough for case studies and hierarchical or Bayesian models, not for a pure supervised model at project level. Volume improves if smaller projects (sote stations, wards, imaging-unit refurbishments) are counted from investment plans.

### Cited Findings
- Finland: 7 counties got new borrowing authorisation for 2026 and 10 for 2027. — [valtioneuvosto.fi 2026](https://valtioneuvosto.fi/-/10623/seitsemalle-hyvinvointialueelle-lainanottovaltuutta-vuodelle-2026); [vm.fi 2027](https://vm.fi/-/kymmenelle-hyvinvointialueelle-lainanottovaltuutta-vuodelle-2027)
- Norway: 5 new loan-financed hospital projects in the 2026 budget. — [regjeringen.no](https://www.regjeringen.no/no/aktuelt/regjeringa-foreslar-auka-lanerammer-pa-om-lag-26-milliardar-kroner-for-a-starte-fem-nye-sjukehusprosjekt-i-2026/id3121687/)
- Denmark: 16 kvalitetsfond projects in total over about 2009–2028 (count **[UNVERIFIED – prior knowledge]**; list partly in [ft.dk Q3 2023](https://ft.dk/samling/20231/almdel/SUU/bilag/348/2890320.pdf)).
- Sweden: about 13 bn SEK per year of regional property investment. — [SKR](https://webbutik.skr.se/download/18.bbb1cad1827012854667b18/1660571563002/Regionernas%20fastighetsnyckeltal%20avseende%202021.pdf)

### Inferences
- A Nordic total of about 15–25 large projects per year, over 10 years, gives roughly 150–250 projects. Linking them to equipment tenders requires fuzzy matching. This is ML-feasible only at the level of buyer × quarter × CPV (lift in equipment tenders after a project milestone), not per-project prediction.

### Gaps
- No authoritative count of healthcare building projects per year per country was found.

## Lead times: approval → construction tender → equipment tenders

### Takeaway
The evidence is thin but consistent: equipment planning starts at concept or pre-project, bulk equipment is bought and installed before opening (with time for testing and training), and some tenders fall after opening. Large projects take about 8 years from decision to opening; Danish overruns add 4–6 years.

### Cited Findings
- Västerås: the 2022 decision targets move-in in 2030, about 8 years. Equipment must be in place, tested and staff trained before opening. — [Region Västmanland 2022](https://region1.regionvastmanland.se/contentassets/461d12666b47440d90e8ea35c51f2598/genomforande-av-nytt-akutsjukhus-vasteras-etapp-1_2022-01-13-lagupplost-1.pdf); [newsletter](https://regionvastmanland.se/contentassets/8c25d31b985e403f99853af3374b58b5/nyhetsbrev-december.pdf)
- Assi: opened March 2026, with the dialysis equipment contract concluded 30.4.2026, i.e. after opening. — [STT](https://www.sttinfo.fi/tiedote/71861402/assi-sairaalan-kayttoonotto-jatkuu-useita-yksikoita-muuttaa-9-1532026?lang=fi); [TED 306904-2026](https://ted.europa.eu/en/notice/306904-2026/pdf)
- NKS: medtech partnership procurement ran from about 2012 to 2018, before and during the phased opening (2016–2018 **[UNVERIFIED]**). — [Upphandling24](https://upphandling24.se/nks-rustar-genom-upphandling)
- Denmark: 4–6 year delays (opinion source). — [Ingeniøren](https://ing.dk/holdning/ministerens-kritik-af-sygehusbyggerier-er-gennemskuelig-teatertorden-budgetter-vil-skride-igen)

### Inferences
- A working prior: big-ticket imaging and radiotherapy are tendered about 12–24 months before opening (they need building integration); general devices about 3–12 months before; some items after opening. The "6–18 months before opening" hypothesis is plausible for the bulk but **not verified** with tender-date data in this session. The user's TED/Hilma panel can test it directly (buyer × CPV 33* lift around known opening dates).

### Gaps
- No systematic measured lead-time dataset was found. It needs to be built from TED/Hilma/Doffin notices around known opening dates (Assi 2026, Nova 2020, Siltasairaala 2023, Gødstrup 2022, Västerås about 2030, etc.).
