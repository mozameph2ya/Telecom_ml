# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb==1.4.3"]
# ///

"""Compare transition probabilities and a distance/time rule on held-out months."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from mobility_transition_audit import query_rows


TRAIN_BEGIN = "2014-06-01"
VALIDATION_BEGIN = "2014-10-01"
TEST_BEGIN = "2014-11-01"
TEST_END = "2014-12-01"
RULE_DISTANCE_KM = 5
RULE_SECONDS = 600
LONG_JUMP_KM = 100
REPLAY_CASES = 200
REPLAY_SEED = 42

TRAIN_COUNTS_SQL = """
CREATE OR REPLACE TEMP TABLE global_edges AS
SELECT origin, destination, count(*) AS n, min(distance_km) AS distance_km
FROM {reference} GROUP BY origin, destination;

CREATE OR REPLACE TEMP TABLE global_origins AS
SELECT origin, sum(n) AS n FROM global_edges GROUP BY origin;

CREATE OR REPLACE TEMP TABLE destinations AS
SELECT destination AS site, sum(n) AS n FROM global_edges GROUP BY destination;

CREATE OR REPLACE TEMP TABLE prior_size AS
SELECT sum(n) + count(*) + 1 AS denominator FROM destinations;

CREATE OR REPLACE TEMP TABLE personal_edges AS
SELECT user_id, origin, destination, count(*) AS n FROM {reference} GROUP BY user_id, origin, destination;

CREATE OR REPLACE TEMP TABLE personal_origins AS
SELECT user_id, origin, sum(n) AS n FROM personal_edges GROUP BY user_id, origin;
"""

FEATURES_SQL = """
SELECT samples.*,
    coalesce(global_edges.n, 0) AS global_edge_count,
    coalesce(global_origins.n, 0) AS global_origin_count,
    coalesce(personal_edges.n, 0) AS personal_edge_count,
    coalesce(personal_origins.n, 0) AS personal_origin_count,
    destinations.n IS NULL AS unseen_destination,
    (coalesce(destinations.n, 0) + 1.0) / (
        prior_size.denominator - coalesce(origin_as_destination.n + 1, 0)
    ) AS destination_prior
FROM {samples} AS samples
CROSS JOIN prior_size
LEFT JOIN global_edges USING (origin, destination)
LEFT JOIN global_origins USING (origin)
LEFT JOIN destinations ON destinations.site = samples.destination
LEFT JOIN destinations AS origin_as_destination ON origin_as_destination.site = samples.origin
LEFT JOIN personal_edges USING (user_id, origin, destination)
LEFT JOIN personal_origins USING (user_id, origin)
"""

GLOBAL_PROBABILITY = "(global_edge_count + beta * destination_prior) / (global_origin_count + beta)"
PERSONAL_PROBABILITY = "(personal_edge_count + alpha * p_global) / (personal_origin_count + alpha)"

SCORE_SQL = f"""
WITH parameters AS (SELECT ?::DOUBLE AS beta, ?::DOUBLE AS alpha),
pooled AS (
    SELECT features.*, alpha, {GLOBAL_PROBABILITY} AS p_global
    FROM {{features}} AS features CROSS JOIN parameters
), personal AS (
    SELECT *, {PERSONAL_PROBABILITY} AS p_personal FROM pooled
)
SELECT * EXCLUDE (alpha),
    -ln(p_global) AS global_score,
    -ln(p_personal) AS personal_score,
    ln(p_global / p_personal) AS relative_score,
    least(distance_km / {RULE_DISTANCE_KM}, {RULE_SECONDS} / elapsed_seconds) AS rule_score
FROM personal
"""

RANK_TEST_SQL = """
CREATE TEMP TABLE ranked_test AS
SELECT *,
    row_number() OVER (ORDER BY global_score DESC, to_row) AS global_rank,
    row_number() OVER (ORDER BY personal_score DESC, to_row) AS personal_rank,
    row_number() OVER (ORDER BY relative_score DESC, personal_score DESC, to_row) AS relative_rank,
    row_number() OVER (ORDER BY rule_score DESC, distance_km DESC, to_row) AS rule_rank,
    lead(origin) OVER timeline = destination
        AND lead(destination) OVER timeline = origin
        AND lead(to_start) OVER timeline <= to_start + INTERVAL 15 MINUTE AS returned_within_15min
FROM scored_test
WINDOW timeline AS (PARTITION BY user_id ORDER BY to_start, to_row)
"""

METHODS = ("global", "personal", "relative", "rule")

EXAMPLE_FIELDS = """
    'u-' || substr(sha256('telecom-mobility-2/' || user_id), 1, 10) AS user_tag,
    from_row, to_row, from_start, to_start, origin, destination, distance_km,
    elapsed_seconds / 60 AS elapsed_minutes, global_edge_count, global_origin_count,
    personal_edge_count, personal_origin_count, p_global, p_personal,
    global_rank, personal_rank, relative_rank, rule_rank, returned_within_15min
"""


def make_splits(connection, parquet, *, score_start=TEST_BEGIN, score_end=TEST_END, allow_empty_test=False):
    connection.execute("""
        CREATE TEMP TABLE moves AS
        SELECT user_id, from_row, to_row, from_start, to_start, distance_km, elapsed_seconds,
            struct_pack(latitude := from_latitude, longitude := from_longitude) AS origin,
            struct_pack(latitude := to_latitude, longitude := to_longitude) AS destination
        FROM read_parquet(?)
        WHERE usable_for_initial_baseline AND to_start >= ?::DATE AND to_start < ?::DATE
    """, [str(parquet), TRAIN_BEGIN, score_end])
    connection.execute("CREATE TEMP TABLE train AS SELECT * FROM moves WHERE to_start < ?::DATE", [VALIDATION_BEGIN])
    connection.execute("""
        CREATE TEMP TABLE validation AS SELECT * FROM moves WHERE to_start >= ?::DATE AND to_start < ?::DATE
    """, [VALIDATION_BEGIN, TEST_BEGIN])
    connection.execute("CREATE TEMP TABLE test AS SELECT * FROM moves WHERE to_start >= ?::DATE", [score_start])
    counts = {split: connection.execute(f"SELECT count(*) FROM {split}").fetchone()[0]
              for split in ("train", "validation", "test")}
    if not (counts["train"] and counts["validation"] and (counts["test"] or allow_empty_test)):
        raise ValueError(f"All chronological splits must contain usable transitions. Got {counts}")
    return counts


def tune_smoothing(connection):
    results_global = query_rows(connection, f"""
        SELECT beta, avg(-ln({GLOBAL_PROBABILITY})) AS nll
        FROM validation_features CROSS JOIN
            (VALUES (1), (5), (10), (25), (50), (100), (250), (500), (1000), (2000)) AS grid(beta)
        GROUP BY beta ORDER BY nll, beta
    """)
    beta = results_global[0]["beta"]
    results_personal = query_rows(connection, f"""
        WITH pooled AS (
            SELECT *, {GLOBAL_PROBABILITY} AS p_global FROM validation_features
            CROSS JOIN (SELECT {int(beta)} AS beta)
        )
        SELECT alpha, avg(-ln({PERSONAL_PROBABILITY})) AS nll
        FROM pooled CROSS JOIN (VALUES (1), (2), (5), (10), (20), (50), (100)) AS grid(alpha)
        GROUP BY alpha ORDER BY nll, alpha
    """)
    return beta, results_personal[0]["alpha"], results_global, results_personal


def rank_summaries(connection):
    summaries = {}
    for method in METHODS:
        summaries[method] = query_rows(connection, f"""
            SELECT count(*) AS events, count(DISTINCT user_id) AS users,
                count(*) FILTER (WHERE global_edge_count = 0) AS unseen_global_edge,
                count(*) FILTER (WHERE unseen_destination) AS unseen_destination,
                count(*) FILTER (WHERE global_edge_count >= 20 AND personal_edge_count = 0
                    AND personal_origin_count >= 10) AS common_globally_unseen_locally,
                count(*) FILTER (WHERE rule_score >= 1) AS meets_distance_time_rule,
                count(*) FILTER (WHERE returned_within_15min) AS observed_return_within_15min,
                count(*) FILTER (WHERE distance_km > {LONG_JUMP_KM}) AS over_100_km,
                median(distance_km) AS median_distance_km,
                median(elapsed_seconds) / 60 AS median_elapsed_minutes
            FROM ranked_test WHERE {method}_rank <= 100
        """)[0]
    overlap = [
        {"method_a": a, "method_b": b, "same_events": connection.execute(f"""
            SELECT count(*) FROM ranked_test WHERE {a}_rank <= 100 AND {b}_rank <= 100
        """).fetchone()[0]}
        for index, a in enumerate(METHODS) for b in METHODS[index + 1:]
    ]
    return summaries, overlap


def select_examples(connection):
    # Show distinct users within each review group so repeated alerts do not dominate the examples.
    selections = {
        "personal_deviation": (
            "global_edge_count >= 20 AND personal_origin_count >= 10 AND personal_edge_count = 0 AND rule_score < 1",
            "relative_rank",
        ),
        "personal_high_surprise": ("personal_rank <= 100", "personal_rank"),
        "globally_unseen": ("global_rank <= 100 AND global_edge_count = 0", "global_rank"),
        "fast_distant_change": ("rule_rank <= 100", "rule_rank"),
    }
    return {
        label: query_rows(connection, f"""
            SELECT {EXAMPLE_FIELDS} FROM ranked_test WHERE {condition}
            QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY {rank}) = 1
            ORDER BY {rank} LIMIT 4
        """)
        for label, (condition, rank) in selections.items()
    }


def prepare_controlled_edits(connection, beta, alpha):
    # The edits deliberately target different signals. They are stress tests, not ground-truth labels.
    connection.execute(f"""
        CREATE TEMP TABLE simulated AS
        WITH ordinary_routes AS (
            SELECT * FROM scored_test
            WHERE personal_edge_count >= 3 AND personal_origin_count >= 10 AND NOT unseen_destination
              AND distance_km BETWEEN 1 AND 25 AND elapsed_seconds BETWEEN 1200 AND 7200
            ORDER BY md5(concat({REPLAY_SEED}, '/seed/', to_row)) LIMIT 4096
        ), detours AS (
            SELECT 'personal_detour' AS scenario, seeds.user_id, seeds.to_row, seeds.origin,
                alternate.destination, alternate.distance_km, seeds.elapsed_seconds
            FROM ordinary_routes AS seeds JOIN global_edges AS alternate ON alternate.origin = seeds.origin
            LEFT JOIN personal_edges AS known ON known.user_id = seeds.user_id AND known.origin = seeds.origin
                AND known.destination = alternate.destination
            WHERE known.n IS NULL AND alternate.n >= 20
                AND alternate.distance_km BETWEEN 0.75 * seeds.distance_km AND 1.25 * seeds.distance_km
            QUALIFY row_number() OVER (PARTITION BY seeds.to_row
                ORDER BY abs(alternate.distance_km - seeds.distance_km), alternate.destination) = 1
            ORDER BY md5(concat({REPLAY_SEED}, '/detour/', to_row)) LIMIT {REPLAY_CASES}
        ), rapid AS (
            SELECT 'compressed_time' AS scenario, user_id, to_row, origin, destination, distance_km,
                45 + to_row % 136 AS elapsed_seconds
            FROM scored_test WHERE personal_edge_count >= 3 AND distance_km BETWEEN 8 AND 25
                AND elapsed_seconds BETWEEN 1800 AND 7200
            ORDER BY md5(concat({REPLAY_SEED}, '/rapid/', to_row)) LIMIT {REPLAY_CASES}
        )
        SELECT * FROM detours UNION ALL SELECT * FROM rapid
    """)
    connection.execute("CREATE TEMP TABLE simulated_features AS " + FEATURES_SQL.format(samples="simulated"))
    connection.execute("CREATE TEMP TABLE simulated_scores AS " + SCORE_SQL.format(features="simulated_features"), [beta, alpha])


def stress_tests(connection, beta, alpha, thresholds):
    prepare_controlled_edits(connection, beta, alpha)
    return {
        method: query_rows(connection, f"""
            SELECT scenario, count(*) AS cases,
                count(*) FILTER (WHERE original.{method}_score >= {float(thresholds[method])}) AS original_flagged,
                count(*) FILTER (WHERE replay.{method}_score >= {float(thresholds[method])}) AS edited_flagged,
                count(*) FILTER (WHERE replay.{method}_score > original.{method}_score + 1e-12) AS score_increased
            FROM simulated_scores AS replay JOIN scored_test AS original USING (to_row)
            GROUP BY scenario ORDER BY scenario
        """)
        for method in METHODS
    }


def prepare_markov_scores(connection):
    connection.execute(TRAIN_COUNTS_SQL.format(reference="train"))
    for split in ("validation", "test"):
        connection.execute(f"CREATE TEMP TABLE {split}_features AS " + FEATURES_SQL.format(samples=split))
    beta, alpha, tuning_global, tuning_personal = tune_smoothing(connection)
    for split in ("validation", "test"):
        connection.execute(f"CREATE TEMP TABLE scored_{split} AS " + SCORE_SQL.format(features=f"{split}_features"), [beta, alpha])
    return beta, alpha, tuning_global, tuning_personal


def experiment(connection, parquet):
    split_rows = make_splits(connection, parquet)
    beta, alpha, tuning_global, tuning_personal = prepare_markov_scores(connection)

    connection.execute(RANK_TEST_SQL)
    thresholds = query_rows(connection, "SELECT " + ", ".join(
        f"quantile_cont({name}_score, 0.99) AS {name}" for name in METHODS
    ) + " FROM scored_validation")[0]
    nll = query_rows(connection, """
        SELECT avg(global_score) AS global_nll, avg(personal_score) AS personal_nll,
            count(*) FILTER (WHERE personal_origin_count = 0) AS no_personal_origin_history,
            count(*) FILTER (WHERE rule_score >= 1) AS matches_original_rule
        FROM scored_test
    """)[0]
    history_breakdown = query_rows(connection, """
        WITH grouped AS (
            SELECT *, CASE WHEN personal_origin_count = 0 THEN 'none'
                WHEN personal_origin_count < 10 THEN '1_to_9' ELSE '10_or_more' END AS history
            FROM scored_test
        )
        SELECT history, count(*) AS rows,
            avg(global_score) AS global_nll, avg(personal_score) AS personal_nll
        FROM grouped GROUP BY history ORDER BY min(personal_origin_count)
    """)
    geography = query_rows(connection, f"""
        SELECT count(*) FILTER (WHERE distance_km > {LONG_JUMP_KM}) AS over_100_km,
            count(*) FILTER (WHERE distance_km > {LONG_JUMP_KM} AND rule_score >= 1)
                AS over_100_km_meeting_rule,
            max(distance_km) AS max_distance_km
        FROM scored_test
    """)[0]
    test_flags = {name: connection.execute(
        f"SELECT count(*) FROM scored_test WHERE {name}_score >= ?", [thresholds[name]]
    ).fetchone()[0] for name in METHODS}
    top100, overlap = rank_summaries(connection)
    with parquet.open("rb") as stream:
        transition_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "design": {
            "train_begin": TRAIN_BEGIN, "validation_begin": VALIDATION_BEGIN,
            "test_begin": TEST_BEGIN, "test_end_exclusive": TEST_END,
            "min_rule_distance_km": RULE_DISTANCE_KM, "max_rule_gap_seconds": RULE_SECONDS,
            "rule_rank_score": "min(distance_km / min_distance_km, max_gap_seconds / elapsed_seconds)",
            "global_probability": "(global_edge_count + beta * destination_prior) / (global_origin_count + beta)",
            "personal_probability": "(personal_edge_count + alpha * global_probability) / (personal_origin_count + alpha)",
            "personal_relative_score": "ln(global_probability / personal_probability)",
            "location_quality_check_distance_km": LONG_JUMP_KM,
            "threshold_quantile_on_validation": 0.99, "replay_seed": REPLAY_SEED,
        },
        "input_transition_sha256": transition_sha256,
        "rows": split_rows,
        "smoothing": {"global_beta": beta, "personal_alpha": alpha,
                      "global_validation_grid": tuning_global, "personal_validation_grid": tuning_personal},
        "test_prediction": nll,
        "test_prediction_by_personal_history": history_breakdown,
        "test_location_quality": geography,
        "validation_score_thresholds": thresholds,
        "test_flags_at_validation_thresholds": test_flags,
        "test_top_100": top100,
        "test_top_100_pairwise_overlap": overlap,
        "controlled_edits": stress_tests(connection, beta, alpha, thresholds),
        "examples": select_examples(connection),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transitions", type=Path, help="Transition Parquet from mobility_transition_audit.py")
    parser.add_argument("--report", required=True, type=Path, help="Output path for the comparison JSON")
    args = parser.parse_args()
    if args.transitions.resolve() == args.report.resolve():
        parser.error("The input and report paths must be distinct")

    with TemporaryDirectory(prefix="mobility-markov-") as spill:
        with duckdb.connect(config={"memory_limit": "3GB", "threads": 4, "temp_directory": spill}) as connection:
            report = experiment(connection, args.transitions)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
