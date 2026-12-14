"""Pinned input, session adjacency, and experiment aggregates."""

import hashlib

import duckdb


SOURCE_DIGEST = "c61dda10f99bb1fee1136271f1afc50a297f9d216c538bfcd7ae570eb2552ae1"


OBSERVATIONS_SQL = """
CREATE TEMP TABLE observations AS
SELECT
    "user id" AS user_id,
    "start time" AS session_start,
    "end time" AS session_end,
    latitude,
    longitude,
    file_row_number AS source_row,
    coalesce(latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180, false) AS located
FROM read_parquet(?, file_row_number = true)
"""

INPUT_SUMMARY_SQL = """
SELECT
    count(*) AS sessions,
    count(DISTINCT user_id) AS users,
    min(session_start) AS first_start,
    max(session_start) AS last_start,
    count(*) FILTER (WHERE latitude IS NULL OR longitude IS NULL) AS missing_coordinates,
    count(*) FILTER (
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL AND NOT located
    ) AS invalid_coordinates,
    count(DISTINCT (latitude, longitude)) FILTER (WHERE located) AS distinct_locations,
    count(*) FILTER (WHERE located) AS located_sessions,
    count(DISTINCT user_id) FILTER (WHERE located) AS located_users,
    count(*) FILTER (WHERE user_id IS NULL OR user_id = '' OR session_start IS NULL) AS invalid_keys,
    count(*) FILTER (WHERE session_end = session_start) AS zero_duration_sessions,
    count(*) FILTER (WHERE session_end IS NULL OR session_end < session_start) AS invalid_end_sessions
FROM observations
"""

TRANSITIONS_SQL = """
CREATE TEMP TABLE transitions AS
WITH sequenced AS (
    SELECT *,
        row_number() OVER (
            PARTITION BY user_id ORDER BY session_start, source_row
        ) AS sequence_no,
        count(*) OVER (PARTITION BY user_id, session_start) AS same_start_count
    FROM observations
),
pairs AS (
    SELECT
        user_id,
        lag(source_row) OVER geocoded AS from_row,
        source_row AS to_row,
        lag(session_start) OVER geocoded AS from_start,
        session_start AS to_start,
        lag(session_end) OVER geocoded AS from_end,
        session_end AS to_end,
        lag(latitude) OVER geocoded AS from_latitude,
        latitude AS to_latitude,
        lag(longitude) OVER geocoded AS from_longitude,
        longitude AS to_longitude,
        sequence_no - lag(sequence_no) OVER geocoded - 1 AS skipped_sessions,
        same_start_count > 1 OR lag(same_start_count) OVER geocoded > 1 AS ambiguous_start
    FROM sequenced
    WHERE located
    WINDOW geocoded AS (PARTITION BY user_id ORDER BY sequence_no)
),
coverage AS (SELECT CAST(? AS DATE) AS low_coverage_date),
changes AS (
    SELECT pairs.*,
        epoch(to_start - from_start) AS elapsed_seconds,
        epoch(to_start - from_end) AS seconds_after_previous_end,
        2 * 6371.0088 * asin(sqrt(least(1.0,
            pow(sin(radians(to_latitude - from_latitude) / 2), 2)
            + cos(radians(from_latitude)) * cos(radians(to_latitude))
            * pow(sin(radians(to_longitude - from_longitude) / 2), 2)
        ))) AS distance_km,
        coalesce(from_end > to_start, false) AS overlapping_pair,
        from_end IS NULL OR to_end IS NULL OR from_end < from_start OR to_end < to_start
            AS invalid_end,
        from_start < low_coverage_date + INTERVAL 1 DAY AND to_start >= low_coverage_date
            AS low_coverage_day
    FROM pairs CROSS JOIN coverage
    WHERE from_row IS NOT NULL
      AND (from_latitude != to_latitude OR from_longitude != to_longitude)
)
SELECT *,
    skipped_sessions = 0 AS strict_adjacent,
    skipped_sessions = 0 AND NOT (ambiguous_start OR overlapping_pair OR invalid_end OR low_coverage_day)
        AS usable_for_initial_baseline
FROM changes
"""

PAIR_COUNTS_SQL = """
    count(*) AS after_dropping_unlocated,
    count(*) FILTER (WHERE skipped_sessions > 0) AS across_coordinate_gap,
    count(*) FILTER (WHERE skipped_sessions > 1) AS across_multiple_unlocated_sessions,
    count(*) FILTER (WHERE strict_adjacent) AS strict_adjacent,
    count(*) FILTER (WHERE strict_adjacent AND ambiguous_start) AS strict_ambiguous_start,
    count(*) FILTER (WHERE strict_adjacent AND overlapping_pair) AS strict_overlapping_pair,
    count(*) FILTER (WHERE strict_adjacent AND invalid_end) AS strict_invalid_end,
    count(*) FILTER (WHERE strict_adjacent AND low_coverage_day) AS strict_low_coverage_day,
    count(*) FILTER (WHERE usable_for_initial_baseline) AS usable_for_initial_baseline
"""

def query_rows(connection, sql):
    result = connection.execute(sql)
    columns = [column[0] for column in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def audit(connection, parquet, coverage_date, transitions_out):
    connection.execute(OBSERVATIONS_SQL, [str(parquet)])
    source = query_rows(connection, INPUT_SUMMARY_SQL)[0]
    if source["invalid_keys"]:
        raise ValueError("User ID and session start are required to preserve session order")
    with parquet.open("rb") as stream:
        source["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()

    connection.execute(TRANSITIONS_SQL, [coverage_date])
    totals = query_rows(connection, f"SELECT {PAIR_COUNTS_SQL} FROM transitions")[0]
    monthly = query_rows(connection, f"""
        SELECT strftime(to_start, '%Y-%m') AS month, {PAIR_COUNTS_SQL}
        FROM transitions GROUP BY month ORDER BY month
    """)
    if transitions_out:
        connection.table("transitions").write_parquet(str(transitions_out), compression="zstd")

    return {
        "source": source,
        "known_low_coverage_date": coverage_date,
        "geocoded_pairs_including_same_location": source["located_sessions"] - source["located_users"],
        "changed_location_pairs": totals,
        "changed_location_pairs_by_month": monthly,
    }


def connect(directory):
    return duckdb.connect(config={"threads": 4, "memory_limit": "3GB", "temp_directory": str(directory)})


def verify_source(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SOURCE_DIGEST:
        raise ValueError("The review refers to a different version of sessions_clean.parquet")
    return digest


def daily_sessions(connection, path):
    return connection.execute('''
        SELECT CAST("start time" AS DATE) AS day, count(*) AS sessions,
               avg((latitude IS NOT NULL AND longitude IS NOT NULL)::DOUBLE) AS geo_share
        FROM read_parquet(?) GROUP BY day ORDER BY day
    ''', [str(path)]).fetchdf()
