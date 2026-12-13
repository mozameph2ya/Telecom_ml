# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb==1.4.3", "scikit-learn==1.8.0", "numpy==2.5.5", "scipy==1.18.1", "joblib==1.6.0"]
# ///

"""Compare Isolation Forest variants with experiment 2 on the same mobility records."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
from joblib import parallel_backend
from sklearn.ensemble import IsolationForest

from mobility_markov import (
    FEATURES_SQL,
    SCORE_SQL,
    TRAIN_COUNTS_SQL,
    LONG_JUMP_KM,
    TRAIN_BEGIN,
    VALIDATION_BEGIN,
    TEST_BEGIN,
    TEST_END,
    make_splits,
    prepare_controlled_edits,
    prepare_markov_scores,
)
from mobility_transition_audit import query_rows


SEED = 42
FIT_BOUNDARIES = ("2014-07-01", "2014-08-01", "2014-09-01", VALIDATION_BEGIN)
FIT_ROWS_PER_MONTH = 50_000
PROFILE_SHRINKAGE = 20
ESTIMATORS = 200
TREE_SAMPLE_SIZE = 1024
DAY_SECONDS = 86400
BASELINES = ("personal", "relative", "rule")
GEOMETRY = ("log_distance", "log_elapsed")
HISTORY = GEOMETRY + ("distance_deviation", "elapsed_deviation")
FORESTS = {
    "forest_geometry": GEOMETRY,
    "forest_history": HISTORY,
    "forest_markov": HISTORY + ("positive_markov_deviation",),
}
METHODS = (*BASELINES, *FORESTS)

PROFILE_SQL = """
CREATE OR REPLACE TEMP TABLE profiles AS
SELECT user_id, count(*) AS history_n,
    median(ln(1 + distance_km)) AS log_distance,
    median(ln(1 + elapsed_seconds)) AS log_elapsed
FROM {reference} WHERE {window} GROUP BY user_id;

CREATE OR REPLACE TEMP TABLE pooled_profile AS
SELECT median(ln(1 + distance_km)) AS log_distance,
    median(ln(1 + elapsed_seconds)) AS log_elapsed
FROM {reference} WHERE {window};
"""

CONTEXT_SQL = f"""
WITH contextualized AS (
    SELECT scored.*,
        coalesce(profiles.history_n, 0) AS profile_history_count,
        ln(1 + scored.distance_km) AS log_distance,
        ln(1 + scored.elapsed_seconds) AS log_elapsed,
        pooled_profile.log_distance + coalesce((profiles.log_distance - pooled_profile.log_distance)
            * profiles.history_n / (profiles.history_n + {PROFILE_SHRINKAGE}), 0) AS profile_log_distance,
        pooled_profile.log_elapsed + coalesce((profiles.log_elapsed - pooled_profile.log_elapsed)
            * profiles.history_n / (profiles.history_n + {PROFILE_SHRINKAGE}), 0) AS profile_log_elapsed
    FROM {{scored}} AS scored CROSS JOIN pooled_profile
    LEFT JOIN profiles USING (user_id)
)
SELECT *, log_distance - profile_log_distance AS distance_deviation,
    log_elapsed - profile_log_elapsed AS elapsed_deviation,
    greatest(relative_score, 0) AS positive_markov_deviation
FROM contextualized
"""


def fit_forest_variants(connection, beta, alpha, window):
    blocks = []
    month_counts = {}
    all_features = FORESTS["forest_markov"]
    for start, end in zip(FIT_BOUNDARIES, FIT_BOUNDARIES[1:]):
        # The records being scored never contribute to their own training profile.
        connection.execute("""
            CREATE OR REPLACE TEMP TABLE earlier_history AS SELECT * FROM train WHERE to_start < ?::DATE
        """, [start])
        connection.execute(TRAIN_COUNTS_SQL.format(reference="earlier_history"))
        connection.execute(PROFILE_SQL.format(reference="earlier_history", window=window))
        connection.execute(f"""
            CREATE OR REPLACE TEMP TABLE fit_month AS
            SELECT * FROM train WHERE to_start >= ?::DATE AND to_start < ?::DATE AND ({window})
            ORDER BY md5(concat({SEED}, '/if-fit/', to_row)), to_row LIMIT {FIT_ROWS_PER_MONTH}
        """, [start, end])
        connection.execute("CREATE OR REPLACE TEMP TABLE fit_features AS " + FEATURES_SQL.format(samples="fit_month"))
        connection.execute("CREATE OR REPLACE TEMP TABLE fit_markov AS " + SCORE_SQL.format(features="fit_features"), [beta, alpha])
        frame = connection.execute("SELECT " + ", ".join(all_features) + " FROM (" +
            CONTEXT_SQL.format(scored="fit_markov") + ") ORDER BY to_row").fetchnumpy()
        block = np.column_stack([frame[feature] for feature in all_features]).astype(np.float32)
        if len(block) < TREE_SAMPLE_SIZE or not np.isfinite(block).all():
            raise ValueError(f"Insufficient or invalid fitting data for {start}")
        blocks.append(block)
        month_counts[start] = len(block)

    fit_matrix = np.concatenate(blocks)
    models = {}
    for name, features in FORESTS.items():
        indices = [all_features.index(feature) for feature in features]
        models[name] = IsolationForest(
            n_estimators=ESTIMATORS, max_samples=TREE_SAMPLE_SIZE, random_state=SEED, n_jobs=4,
        ).fit(fit_matrix[:, indices])
    return models, month_counts


def score_forest_variants(connection, models, split):
    keys = ("scenario", "to_row") if split == "simulated" else ("to_row",)
    all_features = FORESTS["forest_markov"]
    fields = ", ".join((*keys, *all_features))
    frame = connection.execute(f"SELECT {fields} FROM forest_features_{split}").fetchnumpy()
    result = {key: frame[key] for key in keys}
    if len(result["to_row"]) == 0:
        empty_scores = ", ".join(f"NULL::DOUBLE AS {name}_score" for name in models)
        connection.execute(f"CREATE TEMP TABLE compared_{split} AS SELECT *, {empty_scores} FROM forest_features_{split}")
        return
    with parallel_backend("threading", n_jobs=4):
        for name, model in models.items():
            matrix = np.column_stack([frame[feature] for feature in FORESTS[name]]).astype(np.float32)
            result[f"{name}_score"] = -model.score_samples(matrix)

    connection.register("forest_scores", result)
    try:
        connection.execute(f"""
            CREATE TEMP TABLE compared_{split} AS
            SELECT * FROM forest_features_{split} JOIN forest_scores USING ({', '.join(keys)})
        """)
    finally:
        connection.unregister("forest_scores")


def make_ranked_test(connection, thresholds):
    rankings = []
    for method in METHODS:
        secondary = {"relative": "personal_score DESC, ", "rule": "distance_km DESC, "}.get(method, "")
        rankings.append(f"row_number() OVER (ORDER BY {method}_score DESC, {secondary}to_row) AS {method}_rank")
    cutoffs = [f"{method}_score >= ? AS {method}_flag" for method in METHODS]
    connection.execute(f"""
        CREATE TEMP TABLE ranked_november AS
        WITH ranked AS (SELECT *, {', '.join(rankings + cutoffs)} FROM compared_test)
        SELECT *, personal_flag OR relative_flag OR rule_flag AS flagged_by_baseline
        FROM ranked
    """, [thresholds[method] for method in METHODS])


def real_summaries(connection):
    result = {}
    for method in METHODS:
        flagged = query_rows(connection, f"""
            SELECT count(*) AS flags, count(DISTINCT user_id) AS users,
                count(*) FILTER (WHERE NOT flagged_by_baseline) AS additional_to_baselines,
                count(*) FILTER (WHERE NOT flagged_by_baseline AND rule_score < 1)
                    AS additional_also_outside_original_rule,
                count(*) FILTER (WHERE NOT flagged_by_baseline AND rule_score < 1 AND distance_km <= {LONG_JUMP_KM})
                    AS additional_under_100_km_outside_original_rule,
                count(*) FILTER (WHERE distance_km > {LONG_JUMP_KM}) AS over_100_km,
                count(*) FILTER (WHERE elapsed_seconds >= 86400) AS intervals_at_least_24h
            FROM ranked_november WHERE {method}_flag
        """)[0]
        top100 = query_rows(connection, f"""
            SELECT count(*) AS events, count(DISTINCT user_id) AS users,
                count(*) FILTER (WHERE distance_km > {LONG_JUMP_KM}) AS over_100_km,
                count(*) FILTER (WHERE elapsed_seconds >= 86400) AS intervals_at_least_24h,
                count(*) FILTER (WHERE rule_score >= 1) AS meets_original_rule,
                median(distance_km) AS median_distance_km, median(elapsed_seconds) / 60 AS median_elapsed_minutes
            FROM ranked_november WHERE {method}_rank <= 100
        """)[0]
        result[method] = {"october_threshold": flagged, "top_100": top100}
    return result


def controlled_summaries(connection, thresholds):
    baseline_flag = " OR ".join(f"replay.{name}_score >= {float(thresholds[name])}" for name in BASELINES)
    return {
        method: query_rows(connection, f"""
            SELECT scenario, count(*) AS cases,
                count(*) FILTER (WHERE original.{method}_flag) AS original_flagged,
                count(*) FILTER (WHERE replay.{method}_score >= {float(thresholds[method])}) AS edited_flagged,
                count(*) FILTER (WHERE replay.{method}_score >= {float(thresholds[method])}
                    AND NOT ({baseline_flag})) AS edited_additional_to_baselines,
                count(*) FILTER (WHERE replay.{method}_score > original.{method}_score + 1e-12) AS score_increased
            FROM compared_simulated AS replay JOIN ranked_november AS original USING (to_row)
            GROUP BY scenario ORDER BY scenario
        """)
        for method in METHODS
    }


def select_added_examples(connection):
    # Select multiple types for inspection, then prefer different users within each group.
    groups = {
        "farther_than_usual": ("forest_history", "distance_km >= 3 * (exp(profile_log_distance)-1) AND elapsed_seconds BETWEEN 600 AND 7200"),
        "nearby_with_unusually_short_interval": ("forest_history", "distance_km BETWEEN 0.05 AND 5 AND elapsed_seconds <= 120 AND elapsed_seconds <= 0.1 * (exp(profile_log_elapsed)-1)"),
        "nearby_after_long_gap": ("forest_history", "distance_km <= 5 AND elapsed_seconds >= 86400"),
        "geometry_only_examples": ("forest_geometry", "TRUE"),
        "combined_with_markov_examples": ("forest_markov", "TRUE"),
    }
    examples = {}
    for group, (method, condition) in groups.items():
        examples[group] = query_rows(connection, f"""
            SELECT 'u-' || substr(sha256('telecom-mobility-2/' || user_id), 1, 10) AS user_tag,
                from_row, to_row, from_start, to_start, origin, destination, distance_km,
                elapsed_seconds / 60 AS elapsed_minutes, profile_history_count,
                exp(profile_log_distance)-1 AS typical_distance_km,
                (exp(profile_log_elapsed)-1) / 60 AS typical_elapsed_minutes,
                personal_origin_count, personal_edge_count, global_edge_count,
                {method}_rank AS forest_rank, {method}_score AS forest_score,
                personal_rank, relative_rank, rule_rank, rule_score
            FROM ranked_november
            WHERE {method}_flag AND NOT flagged_by_baseline AND rule_score < 1
              AND distance_km <= {LONG_JUMP_KM} AND profile_history_count >= {PROFILE_SHRINKAGE}
              AND ({condition})
            QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY {method}_rank) = 1
            ORDER BY {method}_rank LIMIT 4
        """)
    return examples


def prepare_forest_scores(connection, parquet, bounded_window, include_replay=True, *, score_start=TEST_BEGIN, score_end=TEST_END, allow_empty_test=False):
    rows = make_splits(connection, parquet, score_start=score_start, score_end=score_end, allow_empty_test=allow_empty_test)
    beta, alpha, _, _ = prepare_markov_scores(connection)
    window = f"distance_km <= {LONG_JUMP_KM} AND elapsed_seconds < {DAY_SECONDS}" if bounded_window else "TRUE"
    connection.execute(PROFILE_SQL.format(reference="train", window=window))
    sources = {"validation": "scored_validation", "test": "scored_test"}
    if include_replay:
        prepare_controlled_edits(connection, beta, alpha)
        sources["simulated"] = "simulated_scores"
    for split, source in sources.items():
        connection.execute(f"CREATE TEMP TABLE forest_features_{split} AS SELECT * FROM (" +
            CONTEXT_SQL.format(scored=source) + f") WHERE {window}")

    models, fit_counts = fit_forest_variants(connection, beta, alpha, window)
    for split in sources:
        score_forest_variants(connection, models, split)
    return rows, beta, alpha, window, fit_counts, sources


def experiment(connection, parquet, bounded_window):
    rows, beta, alpha, window, fit_counts, sources = prepare_forest_scores(connection, parquet, bounded_window)
    thresholds = query_rows(connection, "SELECT " + ", ".join(
        f"quantile_cont({method}_score, 0.99) AS {method}" for method in METHODS
    ) + " FROM compared_validation")[0]
    make_ranked_test(connection, thresholds)

    case_ids = connection.execute("SELECT scenario, to_row FROM simulated ORDER BY scenario, to_row").fetchall()
    with parquet.open("rb") as stream:
        input_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "design": {
            "train_begin": TRAIN_BEGIN, "validation_begin": VALIDATION_BEGIN,
            "test_begin": TEST_BEGIN, "test_end_exclusive": TEST_END,
            "forest_fit_rows_by_month": fit_counts,
            "forest_fit_profiles": "For each fitting month, use only earlier training months. October and November use June through September.",
            "forest_fit_and_evaluation_window": window,
            "models": {name: list(features) for name, features in FORESTS.items()},
            "profile_shrinkage": PROFILE_SHRINKAGE,
            "forest_estimator_count": ESTIMATORS, "forest_max_samples_per_tree": TREE_SAMPLE_SIZE,
            "forest_random_state": SEED, "threshold_quantile_on_validation": 0.99,
            "controlled_case_ids_sha256": hashlib.sha256(json.dumps(case_ids).encode()).hexdigest(),
            "versions": {name: version(name) for name in ("duckdb", "numpy", "scipy", "joblib", "scikit-learn")},
        },
        "input_transition_sha256": input_hash,
        "rows": rows,
        "rows_in_evaluation_window": {split: connection.execute(
            f"SELECT count(*) FROM compared_{split}"
        ).fetchone()[0] for split in sources},
        "markov_smoothing": {"beta": beta, "alpha": alpha},
        "validation_score_thresholds": thresholds,
        "november": real_summaries(connection),
        "controlled_edits": controlled_summaries(connection, thresholds),
        "added_examples": select_added_examples(connection),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transitions", type=Path, help="Transition Parquet from mobility_transition_audit.py")
    parser.add_argument("--report", required=True, type=Path, help="Output path for the comparison JSON")
    parser.add_argument("--bounded-window", action="store_true", help="Test sensitivity to excluding jumps over 100 km or gaps of at least 24 hours")
    args = parser.parse_args()
    if args.transitions.resolve() == args.report.resolve():
        parser.error("The input and report paths must be distinct")

    with TemporaryDirectory(prefix="mobility-forest-") as spill:
        with duckdb.connect(config={"memory_limit": "3GB", "threads": 4, "temp_directory": spill}) as connection:
            report = experiment(connection, args.transitions, args.bounded_window)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
