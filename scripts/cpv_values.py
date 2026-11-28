"""Attribute reported tender values to CPV codes without double-counting mixed lots."""

TED_PUBLICATION_PATTERN = r"^ted:[^:]+:([0-9]+-[0-9]+)$"


def register_value_groups(db):
    db.execute("""
        CREATE OR REPLACE TEMP MACRO value_groups(codes, digits) AS
            list_distinct(list_transform(
                list_filter(coalesce(codes, []), lambda code:
                    regexp_full_match(trim(code), '[0-9]{8}(-[0-9])?')),
                lambda code: left(trim(code), digits)
            ))
    """)


def create_value_calls(db, path, currency, grain, exclude_amendments=None):
    # A notice-level amount covers the whole procedure. Attribute it only
    # when all reported CPVs belong to one group at the chosen granularity.
    register_value_groups(db)
    amendment_filter = ""
    filter_params = []
    if exclude_amendments is not None:
        amendment_filter = """
            AND (NOT starts_with(notice_ref, 'ted:') OR (
                starts_with(json_extract_string(raw, '$.notice-type'), 'cn-')
                AND NOT EXISTS (
                    SELECT 1 FROM read_parquet(?) AS amendments
                    WHERE ltrim(amendments.publication_number, '0')
                          = ltrim(regexp_extract(n.notice_ref, ?, 1), '0')
                )
            ))
        """
        filter_params = [str(exclude_amendments), TED_PUBLICATION_PATTERN]
    db.execute(f"""
        CREATE TEMP TABLE value_calls AS
        WITH input AS (
            SELECT tender_id, notice_ref, published_at::DATE AS call_date, lots,
                   value, currency, value_groups(cpv_codes, ?) AS notice_groups,
                   upper(trim(coalesce(country, ''))) AS country,
                   nullif(trim(buyer_id), '') AS buyer_id,
                   nullif(trim(buyer_name), '') AS buyer_name
            FROM read_parquet(?) AS n
            WHERE notice_type = 'competition' AND published_at IS NOT NULL
            {amendment_filter}
            QUALIFY row_number() OVER (PARTITION BY coalesce(tender_id::VARCHAR, notice_ref)
                                       ORDER BY published_at, notice_ref) = 1
        ),
        items AS (
            SELECT notice_ref, value_groups(lot.cpv_codes, ?) AS groups,
                   CASE WHEN upper(trim(lot.currency)) = ? AND lot.value > 0 AND isfinite(lot.value)
                        THEN try_cast(lot.value AS DECIMAL(28,2)) END AS amount
            FROM input, unnest(lots) u(lot)
        ),
        tagged AS (
            SELECT i.*, unnest(i.notice_groups) AS cpv FROM input i
        ),
        lot_amounts AS (
            SELECT t.notice_ref, t.cpv,
                   sum(i.amount) FILTER (WHERE list_contains(i.groups, t.cpv)) AS amount,
                   count(*) FILTER (
                       WHERE len(i.groups) = 0 OR (list_contains(i.groups, t.cpv)
                             AND (len(i.groups) <> 1 OR i.amount IS NULL))
                   ) AS incomplete
            FROM tagged t JOIN items i USING (notice_ref)
            GROUP BY t.notice_ref, t.cpv
        )
        SELECT notice_ref, call_date, buyer_name, cpv, country,
               country || ':' || coalesce('id:' || buyer_id, 'name:' || lower(buyer_name)) AS buyer_key,
               CASE WHEN len(notice_groups) = 1 AND upper(trim(currency)) = ?
                         AND value > 0 AND isfinite(value)
                    THEN try_cast(value AS DECIMAL(28,2))
                    WHEN a.incomplete = 0 THEN a.amount END AS amount
        FROM tagged LEFT JOIN lot_amounts a USING (notice_ref, cpv)
    """, [grain, str(path), *filter_params, grain, currency, currency])


def create_ted_value_awards(db, paths, currency):
    """Read one unambiguous amount per TED award notice in the requested currency."""
    db.execute("""
        CREATE TEMP TABLE award_amounts AS
        WITH raw AS (
            SELECT "publication-number" AS pubno,
                   try_cast(left("publication-date",10) AS DATE) AS day,
                   "classification-cpv" AS codes,
                   CASE WHEN len("tender-value") = 1 AND len("tender-value-cur") = 1
                             AND upper(trim("tender-value-cur"[1])) = ?
                        THEN try_cast("tender-value"[1] AS DECIMAL(28,2)) END AS amount
            FROM read_json(?, format='newline_delimited', maximum_object_size=67108864,
                columns={'publication-number':'VARCHAR','publication-date':'VARCHAR',
                         'classification-cpv':'VARCHAR[]','notice-type':'VARCHAR',
                         'tender-value':'VARCHAR[]','tender-value-cur':'VARCHAR[]'})
            WHERE starts_with("notice-type",'can-standard') OR starts_with("notice-type",'can-social')
        )
        SELECT pubno,min(day) AS day,list_distinct(flatten(list(codes))) AS codes,
               CASE WHEN count(DISTINCT amount) FILTER (WHERE amount > 0) = 1
                    THEN min(amount) FILTER (WHERE amount > 0) END AS awarded_value
        FROM raw WHERE pubno IS NOT NULL AND day IS NOT NULL GROUP BY pubno
    """, [currency, paths])
