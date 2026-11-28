"""Pull every Hilma notice (Finland, 2020-) into data_raw/hilma_notices.jsonl, paging by id (search skip caps at 100k).
Usage: python 02_pull_hilma_all.py"""
import json, pathlib
import hilma

OUT = hilma.HERE / "data_raw" / "hilma_notices.jsonl"
OUT.parent.mkdir(exist_ok=True)
FIELDS = ("id,procurementProjectId,parentId,noticeNumber,noticeOjsNumber,type,mainType,datePublished,projectTitle,"
          "projectShortDescription,objectDescriptions,cpvCodes,organisationName,organisationNationalRegistrationNumber,"
          "organisationDepartment,nutsCodes,mainsiteplaceWorksDeliveries,estimatedValue,currency,isNationalProcurement,"
          "includesFrameworkAgreement,includesDynamicPurcharingSystem,isCorrigendum,isCancelled,isLatest,"
          "tendersOrRequestsToParticipateDueDateTime")


def main():
    last, n, seen = "2000-01-01T00:00:00Z", 0, set()
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            x = json.loads(line); seen.add(x["id"]); n += 1
            last = max(last, x["datePublished"])
    with open(OUT, "a", encoding="utf-8") as fh:
        while True:
            # id and datePublished are string fields: page by ISO date as a quoted string (sorts correctly),
            # ge + dedupe on id handles notices sharing a timestamp
            d = hilma.search({"search": "*", "top": 1000, "orderby": "datePublished asc",
                              "filter": f"datePublished ge {last}", "select": FIELDS})
            v = [x for x in d.get("value", []) if x["id"] not in seen]
            if not v:
                break
            for x in v:
                seen.add(x["id"])
                x.pop("@search.score", None)
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            n += len(v)
            last = v[-1]["datePublished"]
            print(n, last, v[-1]["datePublished"][:10], flush=True)
    print("done", n)


if __name__ == "__main__":
    main()
