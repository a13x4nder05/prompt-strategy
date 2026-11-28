"""Step 16b: pull Poland's national notices (Biuletyn Zamówień Publicznych, e-Zamówienia board API).

Replaces the endpoint guessed in step 16. Checked 28 Nov 2026:
- GET https://ezamowienia.gov.pl/mo-board/api/v1/notice, no key.
- NoticeType is required. CpvCode is a prefix match on any CPV of the notice ("331" works).
- Returns a plain JSON list, at most 500 per page, PageNumber starts at 1. No total count:
  page until a short page.
- Coverage starts Jan 2021 (the new platform). Older BZP notices are not in this API.

Kept: calls (ContractNotice), awards (TenderResultNotice) and intentions to award directly
(AgreementIntentionNotice, mapped to "veat"). The notice HTML is dropped.

Output: data_raw/national/pl_bzp_YYYYMM.jsonl, in the same schema as data_raw/ted_buyer/ted_med_*.jsonl
(ISO3 country, 8-digit CPV without check digit), plus a .done marker per month.

Usage: python 16b_pull_poland_board.py [--inst] [start YYYYMM] [end YYYYMM]   (default 202101 202611)
"""
import json, sys, time, pathlib, datetime as dt
import requests

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)
API = "https://ezamowienia.gov.pl/mo-board/api/v1/notice"
TYPES = {"ContractNotice": "cn-standard", "TenderResultNotice": "can-standard",
         "AgreementIntentionNotice": "veat"}
PREFIXES = ["331", "33000000"]
# --inst: the same buyers' institution precursors (health building works, medical equipment
# maintenance, hospital IT), written to pl_inst_YYYYMM.jsonl for the silent-buyer study.
INST = "--inst" in sys.argv
if INST:
    sys.argv.remove("--inst")
    PREFIXES = ["45215", "50421", "48814"]
    TYPES = {"ContractNotice": "cn-standard", "TenderResultNotice": "can-standard"}
STEM = "pl_inst" if INST else "pl_bzp"
S = requests.Session()
S.headers["Accept"] = "application/json"


def cpvs(s):
    """'33140000-3 (Materiały medyczne),45…' -> ['33140000', '45…']"""
    out = []
    for part in (s or "").split(","):
        c = part.strip()[:8]
        if len(c) == 8 and c.isdigit():
            out.append(c)
    return out


def get(params):
    """The API has outages of a few minutes: back off up to ~10 minutes, then give up (None)."""
    for attempt in range(10):
        try:
            r = S.get(API, params=params, timeout=180)
            if r.status_code == 200:
                d = r.json()
                if isinstance(d, list):
                    return d
            elif r.status_code == 400:
                raise SystemExit(f"bad request {params}: {r.text[:300]}")
        except (requests.RequestException, ValueError):
            pass
        time.sleep(min(10 * (attempt + 1), 90))
    return None


def to_row(x, kind):
    codes = cpvs(x.get("cpvCode"))
    if not any(c.startswith(tuple(PREFIXES)) for c in codes):
        return None
    winners = x.get("contractors") or []
    return {
        "publication-number": "PL-" + (x.get("noticeNumber") or x.get("objectId") or ""),
        "publication-date": (x.get("publicationDate") or "")[:10],
        "notice-type": kind,
        "notice-subtype": "bzp-pl",
        "procedure-type": None,
        "buyer-name": [x.get("organizationName")],
        "buyer-identifier": [x.get("organizationNationalId")] if x.get("organizationNationalId") else [],
        "buyer-country": ["POL"],
        "place-of-performance": [x["organizationProvince"]] if x.get("organizationProvince") else [],
        "classification-cpv": codes,
        "title-proc": [x.get("orderObject")],
        "winner-name": [w.get("contractorName") for w in winners if w.get("contractorName")],
        "winner-identifier": [w.get("contractorNationalId") for w in winners if w.get("contractorNationalId")],
        "winner-country": [w.get("contractorCountry") for w in winners if w.get("contractorCountry")],
        "below-eu-threshold": x.get("isTenderAmountBelowEU"),
        "tender-id": x.get("tenderId"),
        "_source": "ezamowienia-board",
    }


def pull_month(y, m):
    tag = f"{y}{m:02d}"
    out, done = OUT / f"{STEM}_{tag}.jsonl", OUT / f"{STEM}_{tag}.done"
    if done.exists():
        return tag, "skip"
    start = dt.date(y, m, 1)
    end = (start + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
    rows, capped, failed = {}, 0, 0

    def window(ntype, kind, pre, a, b):
        """PageNumber is ignored by the API, so split the date window until it returns < 500.
        Both ends are inclusive and From == To is rejected, so the smallest window is 2 days."""
        nonlocal capped, failed
        d = get(dict(NoticeType=ntype, CpvCode=pre, PublicationDateFrom=a.isoformat(),
                     PublicationDateTo=b.isoformat(), PageSize=500))
        if d is None:
            failed += 1
            return
        if len(d) >= 500 and (b - a).days > 1:
            mid = a + (b - a) // 2
            window(ntype, kind, pre, a, mid)
            window(ntype, kind, pre, mid, b)
            return
        capped += len(d) >= 500
        for x in d:
            r = to_row(x, kind)
            if r:
                rows[r["publication-number"]] = r
        time.sleep(0.2)

    for ntype, kind in TYPES.items():
        for pre in PREFIXES:
            window(ntype, kind, pre, start, end)
    if capped:
        print(f"  {tag}: {capped} two-day windows still hit 500 — some notices missed", flush=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if failed:  # no .done marker: the month is pulled again on the next run
        return tag, f"{len(rows)} (INCOMPLETE: {failed} windows failed, rerun to retry)"
    done.write_text(str(len(rows)))
    return tag, len(rows)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "202101"
    b = sys.argv[2] if len(sys.argv) > 2 else "202611"
    y, m = int(a[:4]), int(a[4:])
    while f"{y}{m:02d}" <= b:
        print(*pull_month(y, m), flush=True)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
