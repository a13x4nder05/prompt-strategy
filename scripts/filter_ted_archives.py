#!/usr/bin/env python3
"""Convert full TED archives to Parquet and remove published amendments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
import json
import multiprocessing
import os
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import duckdb

from filter_ted_amendments import write_monthly_counts


LEGACY_CALL_TYPES = {"3", "C", "D", "H"}
XML_PUBLICATION = re.compile(r"([0-9]+)[_-]([0-9]{4})\.xml", re.IGNORECASE)
LEGACY_REFERENCE = re.compile(r"([0-9]{4})/S\s+[0-9]+-([0-9]+)")
EFORMS_EXTENSION = "{*}UBLExtensions/{*}UBLExtension/{*}ExtensionContent/{*}EformsExtension"


def extract_notice(root, publication_number):
    if root.tag.rsplit("}", 1)[-1] == "TED_EXPORT":
        coded = root.find("{*}CODED_DATA_SECTION")
        raw_date = coded.findtext("{*}REF_OJS/{*}DATE_PUB")
        publication_date = datetime.strptime(raw_date, "%Y%m%d").date()
        doc_type = coded.find("{*}CODIF_DATA/{*}TD_DOCUMENT_TYPE")
        code = doc_type.get("CODE")
        form = root.find("{*}FORM_SECTION/*")
        form_code = form.get("FORM") if form is not None else None
        notice_type = "legacy-" + code
        is_call = code in LEGACY_CALL_TYPES
        cpv_codes = [item.get("CODE") for item in coded.findall("{*}NOTICE_DATA/{*}ORIGINAL_CPV")]
        cpv_codes.extend(item.get("CODE") for item in root.iterfind("{*}FORM_SECTION//{*}CPV_CODE"))
        amendment_kind = None
        if code == "2" or form_code == "F14":
            amendment_kind = "legacy-corrigendum"
        elif code == "K" or form_code == "F20":
            amendment_kind = "contract-modification"
        amends = None
        if amendment_kind:
            reference = root.findtext(".//{*}REF_NOTICE/{*}NO_DOC_OJS") or ""
            match = LEGACY_REFERENCE.search(reference)
            if match:
                year, number = match.groups()
                amends = f"{int(number)}-{year}"
        procedure_id = None
    else:
        raw_date = root.findtext(f"{EFORMS_EXTENSION}/{{*}}Publication/{{*}}PublicationDate")
        publication_date = date.fromisoformat(raw_date[:10])
        notice_type = root.findtext("{*}NoticeTypeCode")
        is_call = notice_type.startswith("cn-")
        cpv_codes = [
            item.text for item in root.iterfind(".//{*}ItemClassificationCode")
            if item.get("listName", "").lower() == "cpv"
        ]
        amends = root.findtext(f"{EFORMS_EXTENSION}/{{*}}Changes/{{*}}ChangedNoticeIdentifier")
        procedure_id = root.findtext("{*}ContractFolderID")
        amendment_kind = None
        if amends:
            amendment_kind = "eforms-change"
        elif notice_type == "can-modif":
            amendment_kind = "contract-modification"
            amends = root.findtext(f"{EFORMS_EXTENSION}/{{*}}ContractModification/{{*}}ChangedNoticeIdentifier")

    return {
        "publication_number": publication_number,
        "publication_date": publication_date.isoformat(),
        "notice_type": notice_type,
        "cpv_codes": sorted({code.strip() for code in cpv_codes if code and code.strip()}),
        "is_call": is_call,
        "amendment_kind": amendment_kind,
        "amends": amends,
        "procedure_id": procedure_id,
    }


def notice_members(source):
    for member in source:
        if not member.isfile():
            continue
        filename = member.name.lower()
        if filename.endswith(".xml"):
            yield member.name, source.extractfile(member)
        elif filename.endswith(".tar.gz"):
            with source.extractfile(member) as compressed:
                with tarfile.open(fileobj=compressed, mode="r|gz") as edition:
                    yield from notice_members(edition)


def parse_archive(job):
    archive, output = job
    count = 0
    with tarfile.open(archive, "r|gz") as source, output.open("w", encoding="utf-8") as sink:
        for member, xml in notice_members(source):
            try:
                with xml:
                    match = XML_PUBLICATION.fullmatch(Path(member).name)
                    if not match:
                        raise ValueError("unexpected notice filename")
                    number, year = match.groups()
                    row = extract_notice(ET.parse(xml).getroot(), f"{int(number)}-{year}")
            except (ET.ParseError, AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"{archive}: cannot parse {member}: {exc}") from exc
            sink.write(json.dumps(row, separators=(",", ":")) + "\n")
            count += 1
    if not count:
        raise ValueError(f"{archive}: no notice XML files found")
    return count


def build_outputs(db, shards, output):
    db.execute("""
        CREATE TEMP TABLE notices AS
        SELECT publication_number, min(publication_date) AS publication_date,
               first(notice_type ORDER BY amendment_kind NULLS LAST, notice_type) AS notice_type,
               coalesce(list_distinct(flatten(list(cpv_codes))), []) AS cpv_codes,
               bool_or(is_call) AS is_call, max(amendment_kind) AS amendment_kind,
               max(amends) AS amends, max(procedure_id) AS procedure_id
        FROM read_json(?, format='newline_delimited',
            columns={publication_number:'VARCHAR', publication_date:'DATE', notice_type:'VARCHAR',
                     cpv_codes:'VARCHAR[]', is_call:'BOOLEAN', amendment_kind:'VARCHAR',
                     amends:'VARCHAR', procedure_id:'VARCHAR'})
        GROUP BY publication_number
    """, [shards])
    db.execute("""
        CREATE TEMP TABLE indexed AS
        SELECT publication_number FROM notices WHERE amendment_kind IS NOT NULL
    """)
    db.execute("""
        CREATE TEMP TABLE clean AS
        SELECT publication_number, publication_date, notice_type, cpv_codes
        FROM notices ANTI JOIN indexed USING (publication_number) WHERE is_call
    """)
    for name, query in {
        "ted-notices-without-amendments": """
            SELECT * EXCLUDE (amendment_kind, amends)
            FROM notices ANTI JOIN indexed USING (publication_number)
        """,
        "ted-amendments": "SELECT * FROM notices SEMI JOIN indexed USING (publication_number)",
        "ted-new-call-notices": "SELECT * FROM clean",
    }.items():
        db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(output / (name + ".parquet"))])
    write_monthly_counts(db, output / "ted-new-calls-by-cpv-month.parquet")
    db.execute("""
        COPY (
            SELECT year(publication_date) AS year, count(*) AS original_notices,
                   count(i.publication_number) AS amendments_removed,
                   count(*) FILTER (WHERE is_call) AS original_calls,
                   count(i.publication_number) FILTER (WHERE is_call) AS call_amendments_removed,
                   count(*) FILTER (WHERE is_call AND i.publication_number IS NULL) AS new_calls
            FROM notices LEFT JOIN indexed i USING (publication_number)
            GROUP BY 1 ORDER BY 1
        ) TO ? (FORMAT CSV, HEADER)
    """, [str(output / "ted-amendments-by-year.csv")])
    total, removed, calls = db.execute("""
        SELECT (SELECT count(*) FROM notices), (SELECT count(*) FROM indexed),
               (SELECT count(*) FROM clean)
    """).fetchone()
    print(f"{total:,} unique notices, {removed:,} amendments removed, {calls:,} calls retained.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--output", required=True, type=Path, help="Directory for the resulting Parquet files and audit.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    archives = list(dict.fromkeys(path.resolve() for path in args.archives))
    for archive in archives:
        if not archive.is_file():
            parser.error(f"archive does not exist: {archive}")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ted-filter-", dir=args.output) as temp:
        staging = Path(temp)
        shards = [staging / f"{index}.jsonl" for index in range(len(archives))]
        jobs = list(zip(archives, shards))
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for archive, count in zip(archives, pool.map(parse_archive, jobs)):
                print(f"{archive.name}: {count:,} notices parsed", flush=True)
        with duckdb.connect(config={"threads": args.workers, "memory_limit": "3GB",
                                    "temp_directory": str(staging / "duckdb")}) as db:
            build_outputs(db, [str(shard) for shard in shards], staging)
        for artifact in staging.iterdir():
            if artifact.suffix in {".parquet", ".csv"}:
                artifact.replace(args.output / artifact.name)


if __name__ == "__main__":
    main()
