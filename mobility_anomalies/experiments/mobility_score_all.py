# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb==1.4.3", "scikit-learn==1.8.0", "numpy==2.5.5", "scipy==1.18.1", "joblib==1.6.0"]
# ///

"""Score every transition candidate in a period using past data only."""

import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from mobility_isolation_forest import prepare_forest_scores
from mobility_markov import TEST_BEGIN, TEST_END, VALIDATION_BEGIN
from mobility_transition_audit import audit, query_rows


QUANTILE = 0.99
RETURN_SECONDS = 120
RETURN_MAX_DISTANCE_KM = 2.5

PREDICTIONS_SQL = f"""
CREATE TEMP TABLE predictions AS
WITH thresholds AS (
    SELECT ?::DOUBLE AS personal, ?::DOUBLE AS relative, ?::DOUBLE AS distance_time,
        ?::DOUBLE AS isolation_forest
), source AS (
    SELECT * FROM read_parquet(?)
), candidates AS (
    SELECT * FROM source WHERE to_start >= ?::DATE AND to_start < ?::DATE
), signals AS (
    SELECT 'u-' || substr(sha256('telecom-mobility-2/' || c.user_id), 1, 10) AS user_tag,
        c.* EXCLUDE (user_id),
        s.personal_origin_count, s.p_global, s.p_personal,
        s.personal_score, s.relative_score, s.rule_score, f.forest_history_score,
        CASE WHEN c.usable_for_initial_baseline
            THEN s.personal_score >= thresholds.personal END AS personal_flag,
        CASE WHEN c.usable_for_initial_baseline
            THEN s.relative_score >= thresholds.relative END AS relative_flag,
        CASE WHEN c.usable_for_initial_baseline
            THEN s.rule_score >= thresholds.distance_time END AS distance_time_flag,
        CASE WHEN f.forest_history_score IS NOT NULL
            THEN f.forest_history_score >= thresholds.isolation_forest END AS forest_flag,
        CASE WHEN c.usable_for_initial_baseline THEN coalesce(
            prior.usable_for_initial_baseline
            AND prior.from_latitude = c.to_latitude AND prior.from_longitude = c.to_longitude
            AND greatest(prior.distance_km, c.distance_km) <= {RETURN_MAX_DISTANCE_KM}
            AND epoch(c.to_start - prior.from_start) BETWEEN 0 AND {RETURN_SECONDS}, false)
            END AS rapid_return_flag
    FROM candidates c CROSS JOIN thresholds
    LEFT JOIN scored_test s USING (to_row)
    LEFT JOIN compared_test f USING (to_row)
    LEFT JOIN source prior ON prior.to_row = c.from_row AND prior.user_id = c.user_id
), typed AS (
    SELECT *, CASE
        WHEN NOT usable_for_initial_baseline THEN 'insufficient_data'
        WHEN rapid_return_flag THEN 'rapid_tower_return'
        WHEN distance_time_flag THEN 'unusual_distance_time'
        WHEN forest_flag THEN 'unusual_distance_time_profile'
        WHEN (personal_flag OR relative_flag) AND personal_origin_count = 0
            THEN 'rare_route_without_personal_history'
        WHEN personal_flag OR relative_flag THEN 'unusual_personal_route'
        ELSE 'below_thresholds'
    END AS predicted_type
    FROM signals
)
SELECT *, CASE WHEN predicted_type = 'insufficient_data' THEN NULL
               WHEN predicted_type = 'below_thresholds' THEN 0 ELSE 1 END AS predicted_anomaly
FROM typed
"""


def calibrate(connection):
    thresholds = query_rows(connection, f"""
        SELECT quantile_cont(personal_score, {QUANTILE}) AS personal,
            quantile_cont(relative_score, {QUANTILE}) AS relative,
            quantile_cont(rule_score, {QUANTILE}) AS distance_time
        FROM scored_validation
    """)[0]
    thresholds["isolation_forest"] = connection.execute(f"""
        SELECT quantile_cont(forest_history_score, {QUANTILE}) FROM compared_validation
    """).fetchone()[0]
    if any(value is None for value in thresholds.values()):
        raise ValueError("October lacks eligible records for one or more score thresholds")
    return thresholds


def predict(connection, transitions, start, end):
    split_rows, beta, alpha, scope, *_ = prepare_forest_scores(
        connection, transitions, True, include_replay=False,
        score_start=start, score_end=end, allow_empty_test=True,
    )
    thresholds = calibrate(connection)
    connection.execute(PREDICTIONS_SQL, [*thresholds.values(), str(transitions), start, end])
    counts = query_rows(connection, """
        SELECT count(*) AS rows,
            count(*) FILTER (WHERE predicted_anomaly = 1) AS flagged,
            count(*) FILTER (WHERE predicted_anomaly = 0) AS below_thresholds,
            count(*) FILTER (WHERE predicted_anomaly IS NULL) AS insufficient_data,
            count(*) FILTER (WHERE forest_history_score IS NOT NULL) AS forest_scored,
            count(*) FILTER (WHERE usable_for_initial_baseline AND personal_score IS NULL) AS missing_eligible_scores,
            count(*) - count(DISTINCT to_row) AS duplicate_events,
            count(*) FILTER (WHERE personal_flag) AS personal_flags,
            count(*) FILTER (WHERE relative_flag) AS relative_flags,
            count(*) FILTER (WHERE distance_time_flag) AS distance_time_flags,
            count(*) FILTER (WHERE forest_flag) AS forest_flags,
            count(*) FILTER (WHERE rapid_return_flag) AS rapid_return_flags
        FROM predictions
    """)[0]
    input_rows = connection.execute("""
        SELECT count(*) FROM read_parquet(?) WHERE to_start >= ?::DATE AND to_start < ?::DATE
    """, [str(transitions), start, end]).fetchone()[0]
    if (counts["rows"] != input_rows or counts["missing_eligible_scores"] or counts["duplicate_events"]
        or counts["flagged"] + counts["below_thresholds"] != split_rows["test"]):
        raise ValueError(f"Incomplete transition predictions: {counts}")
    types = query_rows(connection, """
        SELECT predicted_type, count(*) AS rows FROM predictions GROUP BY predicted_type ORDER BY predicted_type
    """)
    return {
        "period": {"start": start, "end_exclusive": end},
        "train_rows": split_rows["train"], "calibration_rows": split_rows["validation"],
        "calibration_start": VALIDATION_BEGIN, "calibration_end_exclusive": TEST_BEGIN,
        "calibration_quantile": QUANTILE, "thresholds": thresholds,
        "markov_smoothing": {"beta": beta, "alpha": alpha}, "forest_scope": scope,
        "rapid_return": {"max_elapsed_seconds": RETURN_SECONDS, "max_distance_km": RETURN_MAX_DISTANCE_KM,
                         "comparison": "Immediate A-to-B-to-A using observations up to the closing transition only"},
        "counts": counts, "by_primary_type": {row["predicted_type"]: row["rows"] for row in types},
    }


def database(temp):
    return duckdb.connect(config={"threads": 4, "memory_limit": "3GB", "temp_directory": temp})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sessions", type=Path, help="Source sessions_clean.parquet")
    inputs.add_argument("--transitions", type=Path, help="Transition Parquet from the transition audit")
    parser.add_argument("--start", type=date.fromisoformat, default=date.fromisoformat(TEST_BEGIN))
    parser.add_argument("--end", type=date.fromisoformat, default=date.fromisoformat(TEST_END))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (date.fromisoformat(TEST_BEGIN) <= args.start < args.end):
        parser.error(f"Require {TEST_BEGIN} <= --start < --end to keep scoring after calibration")

    args.output.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output / "predictions.parquet"
    if predictions_path.resolve() in {item.resolve() for item in (args.sessions, args.transitions) if item}:
        parser.error("The predictions path must differ from the input")
    with TemporaryDirectory(prefix="mobility-score-all-") as temp:
        transitions = args.transitions
        if args.sessions:
            transitions = Path(temp) / "transitions.parquet"
            with database(temp) as connection:
                audit(connection, args.sessions, date(2014, 10, 12), transitions)
        with database(temp) as connection:
            report = predict(connection, transitions, args.start, args.end)
            connection.sql("SELECT * FROM predictions ORDER BY to_start, to_row").write_parquet(
                str(predictions_path), compression="zstd",
            )
    report_text = json.dumps(report, indent=2, default=str) + "\n"
    (args.output / "summary.json").write_text(report_text, encoding="utf-8")
    print(report_text, end="")


if __name__ == "__main__":
    main()
