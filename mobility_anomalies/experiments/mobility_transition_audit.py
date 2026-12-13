# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb==1.4.3"]
# ///

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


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

PAIR_PROFILES_SQL = """
SELECT strict_adjacent,
    count(*) AS pairs,
    quantile_cont(distance_km, 0.5) AS median_distance_km,
    quantile_cont(distance_km, 0.95) AS p95_distance_km,
    quantile_cont(elapsed_seconds / 60, 0.5) AS median_elapsed_minutes,
    quantile_cont(elapsed_seconds / 60, 0.95) AS p95_elapsed_minutes
FROM transitions
GROUP BY strict_adjacent
ORDER BY strict_adjacent DESC
"""

CANDIDATES_SQL = """
SELECT min_distance_km, max_minutes,
    count(to_row) AS after_dropping_unlocated,
    count(to_row) FILTER (WHERE skipped_sessions > 0) AS across_coordinate_gap,
    count(to_row) FILTER (WHERE strict_adjacent) AS strict_adjacent,
    count(to_row) FILTER (WHERE usable_for_initial_baseline) AS usable_for_initial_baseline,
    count(DISTINCT user_id) FILTER (WHERE usable_for_initial_baseline) AS usable_users
FROM (VALUES (2, 5), (5, 10), (10, 15)) AS thresholds(min_distance_km, max_minutes)
LEFT JOIN transitions ON distance_km >= min_distance_km
    AND elapsed_seconds > 0 AND elapsed_seconds <= max_minutes * 60
GROUP BY min_distance_km, max_minutes
ORDER BY min_distance_km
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
        "pair_profiles": query_rows(connection, PAIR_PROFILES_SQL),
        "short_jump_candidates": query_rows(connection, CANDIDATES_SQL),
    }


def main():
    parser = argparse.ArgumentParser(description="Audit observed location changes in Shanghai Telecom sessions.")
    parser.add_argument("parquet", type=Path, help="Path to sessions_clean.parquet")
    parser.add_argument("--report", type=Path, required=True, help="Output path for the aggregate JSON report")
    parser.add_argument("--transitions-out", type=Path, help="Optional output path for the local transition Parquet")
    parser.add_argument("--coverage-date", type=date.fromisoformat, default=date(2014, 10, 12))
    args = parser.parse_args()

    paths = [path.resolve() for path in (args.parquet, args.report, args.transitions_out) if path is not None]
    if len(set(paths)) != len(paths):
        parser.error("The input and output paths must be distinct")

    with TemporaryDirectory(prefix="mobility-audit-spill-") as spill:
        with duckdb.connect(config={"memory_limit": "3GB", "threads": 4, "temp_directory": spill}) as connection:
            report = audit(connection, args.parquet, args.coverage_date, args.transitions_out)
    args.report.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
