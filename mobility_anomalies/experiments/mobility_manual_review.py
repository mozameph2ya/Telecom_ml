# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb==1.4.3", "scikit-learn==1.8.0", "numpy==2.5.5", "scipy==1.18.1", "joblib==1.6.0"]
# ///

"""Create a blind review pool and score annotations only after the review is complete."""

import argparse
import hashlib
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from mobility_isolation_forest import METHODS, prepare_forest_scores
from mobility_transition_audit import query_rows


PER_METHOD = 50
SAMPLE_SALT = "mobility-review-v1"
LABELS = {
    "B": "plausible unusual mobility supported by personal history and surrounding records",
    "G": "actionable inconsistency in the recorded distance or timing",
    "S": "short tower oscillation supported by a local reversal or repeated switching",
    "N": "ordinary or recurrent movement with no meaningful deviation in context",
    "U": "insufficient or ambiguous evidence",
}

CONTEXT_SQL = """
WITH train_destination AS (
    SELECT user_id, destination, count(*) AS visits FROM train GROUP BY user_id, destination
), train_typical AS (
    SELECT user_id, count(*) AS observations, median(distance_km) AS distance_km,
        median(elapsed_seconds) AS elapsed_seconds
    FROM train WHERE distance_km <= 100 AND elapsed_seconds < 86400 GROUP BY user_id
), november_routes AS (
    SELECT user_id, origin, destination, count(*) AS observations
    FROM test GROUP BY user_id, origin, destination
)
SELECT t.to_row, t.from_row, t.from_start, t.to_start, t.distance_km, t.elapsed_seconds,
    t.origin, t.destination, t.personal_origin_count, t.personal_edge_count,
    t.global_edge_count, t.global_origin_count, coalesce(v.visits, 0) AS user_train_destination_count,
    p.observations AS user_profile_count, p.distance_km AS typical_distance_km,
    p.elapsed_seconds AS typical_elapsed_seconds, n.observations AS user_november_edge_count
FROM {score_table} t
JOIN chosen_rows USING (to_row)
LEFT JOIN train_destination v USING (user_id, destination)
LEFT JOIN train_typical p USING (user_id)
LEFT JOIN november_routes n USING (user_id, origin, destination)
"""

RAW_CONTEXT_SQL = """
CREATE TEMP TABLE review_timeline AS
SELECT file_row_number AS source_row, "user id" AS user_id,
    "start time" AS started, "end time" AS ended, latitude, longitude,
    row_number() OVER (PARTITION BY "user id" ORDER BY "start time", file_row_number) AS sequence_no
FROM read_parquet(?, file_row_number=true) AS source
SEMI JOIN review_users AS selected ON selected.user_id = source."user id";
"""


def database(spill):
    return duckdb.connect(config={"memory_limit": "3GB", "threads": 4, "temp_directory": spill})


def top_rows(connection, method):
    secondary = {"relative": "personal_score DESC, ", "rule": "distance_km DESC, "}.get(method, "")
    return [row[0] for row in connection.execute(f"""
        SELECT to_row FROM compared_test ORDER BY {method}_score DESC, {secondary}to_row LIMIT {PER_METHOD}
    """).fetchall()]


def site_distance(latitude, longitude, point):
    delta_lat = radians(latitude - point["latitude"])
    delta_lon = radians(longitude - point["longitude"])
    haversine = sin(delta_lat / 2)**2 + cos(radians(latitude)) * cos(radians(point["latitude"])) * sin(delta_lon / 2)**2
    return 2 * 6371.0088 * asin(sqrt(min(1.0, haversine)))


def summarize_context(case, raw_rows):
    timeline = []
    for row in raw_rows:
        item = {"offset_seconds": row["offset_seconds"], "session_seconds": row["session_seconds"]}
        latitude, longitude = row["latitude"], row["longitude"]
        if latitude is None or longitude is None:
            item["site"] = "?"
        else:
            a = site_distance(latitude, longitude, case["origin"])
            b = site_distance(latitude, longitude, case["destination"])
            if a == 0 or b == 0:
                item["site"] = "A" if a == 0 else "B"
            else:
                item["site"] = ("a" if a < b else "b") if min(a, b) <= 2 else "x"
                item["km_from_a"] = round(a, 2)
                item["km_from_b"] = round(b, 2)
        if row["source_row"] == case["from_row"]:
            case["seconds_after_previous_end"] = row["offset_seconds"] * -1 - row["session_seconds"]
        timeline.append(item)
    return timeline


def collect_blind_cases(connection, sessions, ordered_rows, *, score_table="compared_test"):
    connection.execute("CREATE TEMP TABLE chosen_rows AS SELECT unnest(?::BIGINT[]) AS to_row", [ordered_rows])
    cases = {item["to_row"]: item for item in query_rows(connection, CONTEXT_SQL.format(score_table=score_table))}
    connection.execute(f"CREATE TEMP TABLE review_users AS SELECT DISTINCT user_id FROM {score_table} JOIN chosen_rows USING (to_row)")
    connection.execute(RAW_CONTEXT_SQL, [str(sessions)])
    nearby = {row: [] for row in ordered_rows}
    for item in query_rows(connection, """
        SELECT c.to_row, context.source_row, context.latitude, context.longitude,
            epoch(context.started - target.started) AS offset_seconds,
            epoch(context.ended - context.started) AS session_seconds
        FROM chosen_rows c JOIN review_timeline target ON target.source_row = c.to_row
        JOIN review_timeline context ON context.user_id = target.user_id
            AND context.sequence_no BETWEEN target.sequence_no - 4 AND target.sequence_no + 4
        ORDER BY c.to_row, context.sequence_no
    """):
        nearby[item["to_row"]].append(item)

    annotated_context = []
    for review_id, row in enumerate(ordered_rows, start=1):
        case = cases[row]
        case["review_id"] = review_id
        case["timeline"] = summarize_context(case, nearby[row])
        if "seconds_after_previous_end" not in case:
            raise ValueError(f"Could not establish source adjacency for row {row}")
        annotated_context.append(case)
    return annotated_context


def sample(transitions, sessions, output):
    with TemporaryDirectory(prefix="mobility-review-") as spill:
        with database(spill) as connection:
            prepare_forest_scores(connection, transitions, True, include_replay=False)
            bounded = top_rows(connection, "forest_history")
        with database(spill) as connection:
            rows, *_ = prepare_forest_scores(connection, transitions, False, include_replay=False)
            nominations = {method: top_rows(connection, method) for method in ("global", *METHODS)}
            nominations["forest_history_bounded"] = bounded
            nominations["random"] = [row[0] for row in connection.execute(f"""
                SELECT to_row FROM compared_test ORDER BY md5(concat(?, '/random/', to_row)), to_row LIMIT {PER_METHOD}
            """, [SAMPLE_SALT]).fetchall()]

            all_ids = sorted(set().union(*nominations.values()), key=lambda i: hashlib.sha256(
                f"{SAMPLE_SALT}/blind/{i}".encode()).digest())
            blind_ids = {row: index for index, row in enumerate(all_ids, start=1)}
            annotated_context = collect_blind_cases(connection, sessions, all_ids)

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "blind_cases.json", annotated_context)
    write_json(output / "nominations.json", {
        "test_population": rows["test"],
        "per_method": PER_METHOD,
        "sample_salt": SAMPLE_SALT,
        "groups": {method: [blind_ids[row] for row in group] for method, group in nominations.items()},
    })
    print(f"Prepared {len(annotated_context)} blind cases across {len(nominations)} groups.")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def load_annotations(blind_cases, annotations_path):
    annotation_groups = json.loads(annotations_path.read_text(encoding="utf-8"))
    annotations = {}
    for group in annotation_groups:
        if group["label"] not in LABELS or not group["reason"]:
            raise ValueError(f"Invalid annotation group {group}")
        for review_id in group["cases"]:
            if review_id in annotations:
                raise ValueError(f"Duplicate annotation for blind case {review_id}")
            annotations[review_id] = {"label": group["label"], "reason": group["reason"]}

    if set(annotations) != {case["review_id"] for case in blind_cases}:
        raise ValueError("Every blind case requires exactly one annotation")
    return annotations


def score(blind_directory, annotations_path, output):
    blind_cases = json.loads((blind_directory / "blind_cases.json").read_text(encoding="utf-8"))
    nominations = json.loads((blind_directory / "nominations.json").read_text(encoding="utf-8"))
    annotations = load_annotations(blind_cases, annotations_path)
    groups = nominations["groups"]
    case_by_id = {case["review_id"]: case for case in blind_cases}
    membership = {review_id: [group for group, ids in groups.items() if review_id in ids]
                  for review_id in annotations}
    results = {}
    rule_ids = set(groups["rule"])
    for group, review_ids in groups.items():
        if len(set(review_ids)) != PER_METHOD:
            raise ValueError(f"Expected {PER_METHOD} unique cases for {group}")
        counts = {label: sum(annotations[i]["label"] == label for i in review_ids) for label in LABELS}
        quality_ids = [i for i in review_ids if annotations[i]["label"] in ("G", "S")]
        quality_pairs = {tuple(sorted((tuple(case_by_id[i]["origin"].values()),
                                       tuple(case_by_id[i]["destination"].values())))) for i in quality_ids}
        results[group] = {
            "reviewed": len(review_ids), "label_counts": counts,
            "useful_total": counts["B"] + counts["G"] + counts["S"],
            "behavior_only": counts["B"], "data_quality_only": counts["G"] + counts["S"],
            "data_quality_distinct_unordered_pairs": len(quality_pairs),
            "data_quality_outside_rule_top_50": sum(i not in rule_ids for i in quality_ids),
        }
    write_json(output, {
        "test_population": nominations["test_population"], "n_unique_cases": len(blind_cases),
        "sample_salt": nominations["sample_salt"], "rubric": LABELS, "results": results,
        "cases": [{**case, **annotations[case["review_id"]], "nominated_by": membership[case["review_id"]]}
                  for case in blind_cases],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("sample")
    create.add_argument("transitions", type=Path)
    create.add_argument("sessions", type=Path)
    create.add_argument("output_directory", type=Path)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("blind_directory", type=Path)
    evaluate.add_argument("annotations", type=Path)
    evaluate.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.transitions, args.sessions, args.output_directory)
    else:
        score(args.blind_directory, args.annotations, args.output)


if __name__ == "__main__":
    main()
