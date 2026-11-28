---
pretty_name: "Win before the tender drops — European public procurement sample (PromptHack 05)"
license: other
license_name: viran-prompthack-05-research
language: [en, fi, sv, nb, da, de, fr, es, it, pl, pt, nl, el, ro, cs, hu, et, lv, lt, hr, sl, sk, bg]
tags: [public-procurement, tenders, government, europe, ted, hackathon]
size_categories: [10K<n<100K]
configs:
- config_name: notices
  data_files: data/notices.parquet
  default: true
- config_name: documents
  data_files: data/documents.parquet
extra_gated_heading: "Access the PromptHack 05 dataset"
extra_gated_prompt: "This dataset is shared for the PromptHack 05 hackathon and for research. Notices contain procurement officers' names and contact details as the buyers published them; do not use them for marketing or outreach campaigns."
extra_gated_fields:
  Name: text
  Team or affiliation: text
  I will use this data for the hackathon or research only and will not use the personal data in it for outreach: checkbox
extra_gated_button_content: "Get access"
---

# Win before the tender drops — PromptHack 05 dataset

*From [Viran](https://viran.ai): public tender intelligence across 80+ countries. This sample covers Europe.*

This dataset holds **12,850 European public procurement procedures** (tenders), built from notices on TED and 90 national portals in 32 countries. It is a sample for exploring how public demand forms and how it could be spotted before a tender is published. **5,877** of the tenders come with the extracted text of their tender documents.

## Files

| File | Rows | What |
|---|---|---|
| `data/notices.parquet` | 28,524 | One row per published notice. **Group by `tender_id`** to get a tender's whole history. Lots and awards are nested in each row. |
| `data/documents.parquet` | 55,393 | One row per document file, with its extracted text. Join on `tender_id` or `notice_ref`. |

### `notices.parquet`

- **Identity:** `tender_id` is the procedure, shared by all its notices. `notice_ref` is the notice's public id (`source:country:external_id`, e.g. `ted:FI:602855-2026`) and `url` is its page.
- **`notice_type`:** `prior_info` (PIN, market consultation, planned procurement), `competition` (the call), `award`, `modification` or `cancellation`.
- **Fields:** `published_at`, `source`, `country`, `title`, `description`, `buyer_name`, `buyer_id`, `procedure_type`, `contracting_system`, `cpv_codes`, `nuts_codes`, `value`, `currency`, `deadline`, `documents_url`.
- **`lots`:** a list of `{lot_ref, title, description, cpv_codes, value, currency, contract_start, contract_end, contract_duration_days}`.
- **`awards`:** a list of `{lot_ref, company, company_id, company_country, value, currency, awarded_at, tenders_received}`. `tenders_received` is the number of bids.
- **`ted_fields`:** JSON text with TED eForms fields not in the columns above:
  - award criteria with weights;
  - framework or DPS use;
  - maximum renewals;
  - contract start and end;
  - EU funds;
  - SME suitability;
  - selection criteria.
- **`raw`:** the full source payload as published, as JSON text.

### `documents.parquet`

`document_id`, `filename`, `file_path` (a member of an archive has its own path), `extraction`, `unread`, `text`.
- **`extraction`:** how the text was read:
  - `pdftotext`: the PDF's text layer;
  - `soffice…` / `ooxml`: Office files;
  - `claude-haiku` / `dots.ocr`: scanned pages transcribed by a vision model;
  - `text`.
- **`unread`:** what is missing, e.g. `ocr_page_cap`, meaning some pages were not run through OCR; their text layer is still included.
- **Page markers:** PDF text carries `--- page N ---` markers.

## Quick start

Accept the access terms on this page, then:

```bash
pip install -U huggingface_hub
hf auth login   # a read token from https://huggingface.co/settings/tokens
hf download viran-ai/win-before-the-tender-drops --repo-type dataset --local-dir win-before-the-tender-drops
```

```sql
-- duckdb: one tender's history
SELECT published_at, notice_type, title, awards FROM 'data/notices.parquet'
WHERE tender_id = '...' ORDER BY published_at;

-- tenders and their notice types
SELECT tender_id, list(notice_type ORDER BY published_at) AS history, any_value(buyer_name) AS buyer
FROM 'data/notices.parquet' GROUP BY tender_id LIMIT 20;

-- search document text
SELECT tender_id, filename, left(text, 300) FROM 'data/documents.parquet' WHERE text ILIKE '%hankesuunnitelm%' LIMIT 20;
```

## Things to know

- **TED history here starts in Dec 2025.** National sources go further back; TED's own API (`https://api.ted.europa.eu/v3/notices/search`, no key) has everything.
- **Bid counts and contract durations** come mostly from TED; bid counts also from Finland's Hilma and Portugal's BASE.
- **Documents exist only for procedures from about June 2026 onward.** Very large files and very long packages were capped.
- **Grouping by `tender_id` follows the identifiers notices declare and misses some links.** A national portal's award notice can sit under a different `tender_id` than its call, and a PIN under a different one than the call it announced.
- **Values** can be framework ceilings, placeholders or typos.
- **Labels:** `prior_info` also contains direct-award announcements, and some national `modification` notices are corrigenda.

Notices come from TED and national procurement portals. TED content is reusable under the European Commission's reuse policy; national portals publish under their own terms. Use the dataset for the hackathon and research.
