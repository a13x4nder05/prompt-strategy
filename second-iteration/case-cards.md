# Public precursor case

## Carmarthenshire County Council and partner councils · civil engineering contractors

This is an independently checked dataset example for a longer forecasting
horizon. It is outside the 14-day pilot and was identified during data review.
It does not count toward the scorer's held-out performance.

- **Public on 28 August 2026.** The first version of the planned procurement
  notice listed the framework information document. The attachment in the
  Viran archive (document `14562633`, notice
  `uk_find_a_tender:GB:082237-2026`, extracted page 27) gives the following
  indicative date. [Sell2Wales advance notice and document listing](https://www.sell2wales.gov.wales/search/show/search_view.aspx?ID=AUG652860)

  > Anticipated date for publication – w/c  
  > 05/10/2026
- **First tender on 15 October 2026.** The official notice identifies the same
  buyer and framework and carries the same procurement identifier
  `ocds-h6vhtk-051f41`. It is recorded in Viran as
  `uk_find_a_tender:GB:097425-2026`. [First tender notice version](https://www.sell2wales.gov.wales/Search/Show/Search_View.aspx?ID=OCT667681&version=1)
- **Time from public signal to call.** 48 days. This is the interval between the
  source notice and the first tender, with no model alert timestamp.
- **Supplier action at the advance date.** Review likely framework lots and
  prepare evidence of prior civil engineering work. The stated publication
  week was indicative and the final scope belonged to the eventual call.

## Varsinais-Suomen hyvinvointialue · nurse-call and personal-safety system

The exploratory cue-screened queue built with the lexical comparison encoder
flagged this planning notice for CPV group 331. A blind review found explicit
advance evidence. The raw model had no verified later call for this case.

- **Public on 4 September 2026.** The buyer opened a market consultation for a
  nurse-call and personal-safety system. Viran notice
  `hilma:FI:56190_20260904`. [Hilma notice](https://www.hankintailmoitukset.fi/fi/public/procedure/36663/enotice/56190/) · [EU Publications Office record](https://op.europa.eu/lt/web/public-procurement/procurement-details/-/procurement/444743a1-0999-38a7-8cf2-59d3d4881ef4)
- **Alert scored on 17 October 2026.** The selected passage states that
  the framework will be openly competed and gives a provisional timetable.

  > Kyseessä on puitejärjestely, joka kilpailutetaan avoimena menettelynä. Varsinainen tarjouspyyntö julkaistaan Hilmaan alustavan aikataulun mukaisesti alkuvuodesta 2027.

- **Outcome.** No matching call was recorded in the 14-day window. The notice's
  indicative early-2027 timing falls outside it, so this is an example of
  source relevance without a confirmed forecast hit.

**Supplier draft.** Varsinais-Suomen hyvinvointialue is preparing an openly
competed framework for a nurse-call and personal-safety system. Review the
consultation's integration and alerting requirements and monitor Hilma for
the invitation. The publication timetable is provisional.

## HUS-yhtymä · eye-brachytherapy inputs

The E5 exploratory queue surfaced the same RFI under two adjacent medical
groups. The review treats it as one possible procurement. The original
notice was dated **6 October 2026** and the queue scored it on
**17 October 2026**. The Viran archive identifies it as
`ted:FI:685994-2026` and also includes its Hilma record. [Hilma notice](https://www.hankintailmoitukset.fi/fi/public/procedure/38189/enotice/58688/) · [TED notice](https://ted.europa.eu/en/notice/-/detail/685994-2026)

> Request for information: Radioactive seeds (I-125) and plaques (Ru-106) used in eye brachytherapy

**Supplier draft.** HUS is requesting information on I-125 seeds and
Ru-106 plaques for eye brachytherapy. Suppliers of those products can
monitor Hilma for a possible invitation. The RFI gives no confirmed
competition date, award or purchase volume in the cited passage.

No matching later competition was recorded in the 14-day follow-up.
This was a reviewed research alert with a grounded product description.
There is no verified lead time to a later call.
