# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb==1.4.3", "scikit-learn==1.8.0", "numpy==2.5.5", "scipy==1.18.1", "joblib==1.6.0"]
# ///

"""Produce separate review queues for unusual mobility and technical observations."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import date
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from mobility_isolation_forest import prepare_forest_scores
from mobility_markov import EXAMPLE_FIELDS, RANK_TEST_SQL
from mobility_transition_audit import audit, query_rows


LIMIT = 50
TECHNICAL_LABELS = {"G", "S"}


def merge_rankings(absolute, relative):
    """Alternate the two rankings and emit each source event only once."""
    seen = set()
    for pair in zip_longest(absolute, relative):
        for event_id in pair:
            if event_id is not None and event_id not in seen:
                seen.add(event_id)
                yield event_id


def take_first(events, count, excluded=()):
    excluded = set(excluded)
    selected = []
    for event_id in events:
        if event_id not in excluded:
            selected.append(event_id)
            if len(selected) == count:
                break
    return selected


def take_query_ids(connection, sql):
    return [row[0] for row in connection.execute(sql).fetchall()]


def load_verified_reviews(connection, path):
    if path is None:
        return {}
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    indexed = {case["to_row"]: case for case in cases}
    if len(indexed) != len(cases):
        raise ValueError("Manual review contains duplicate source row IDs")
    rows = connection.execute("""
        SELECT to_row, from_row, from_start, to_start, origin, destination
        FROM scored_test WHERE to_row IN (SELECT unnest(?::BIGINT[]))
    """, [list(indexed)]).fetchall()
    if len(rows) != len(cases):
        raise ValueError("The manual review belongs to a different transition snapshot")
    for to_row, from_row, from_start, to_start, origin, destination in rows:
        case = indexed[to_row]
        if (from_row, str(from_start), str(to_start), origin, destination) != (
            case["from_row"], case["from_start"], case["to_start"], case["origin"], case["destination"],
        ):
            raise ValueError(f"The manual review no longer matches source row {to_row}")
    return indexed


def assemble_queues(connection, transitions, review_path):
    split_rows, beta, alpha, *_ = prepare_forest_scores(connection, transitions, True, include_replay=False)
    connection.execute(RANK_TEST_SQL)
    reviews = load_verified_reviews(connection, review_path)

    absolute = take_query_ids(connection, "SELECT to_row FROM ranked_test ORDER BY personal_rank")
    relative = take_query_ids(connection, "SELECT to_row FROM ranked_test ORDER BY relative_rank")
    rule = take_query_ids(connection, f"SELECT to_row FROM ranked_test ORDER BY rule_rank LIMIT {LIMIT}")
    forest = take_query_ids(connection, f"""
        SELECT to_row FROM compared_test ORDER BY forest_history_score DESC, to_row LIMIT {LIMIT}
    """)
    raw_top = take_first(merge_rankings(absolute, relative), LIMIT)

    ordinary = {row for row, case in reviews.items() if case["label"] == "N"}
    reviewed_technical = [row for row, case in reviews.items() if case["label"] in TECHNICAL_LABELS]
    # The queues retain the original human verdict and the signal that nominated each event.
    technical = list(merge_rankings(rule, forest))
    technical = [row for row in dict.fromkeys([*technical, *reviewed_technical]) if row not in ordinary]
    behavior = take_first(merge_rankings(absolute, relative), LIMIT, excluded=(*technical, *ordinary))

    chosen = list(dict.fromkeys([*raw_top, *behavior, *technical]))
    connection.execute("CREATE TEMP TABLE output_ids AS SELECT unnest(?::BIGINT[]) AS to_row", [chosen])
    evidence = {case["to_row"]: case for case in query_rows(connection, f"""
        SELECT {EXAMPLE_FIELDS}, global_score, personal_score, relative_score, rule_score
        FROM ranked_test JOIN output_ids USING (to_row)
    """)}
    rule_ids = set(rule)
    forest_ranks = {row: rank for rank, row in enumerate(forest, 1)}

    def describe(events):
        result = []
        for position, event_id in enumerate(events, 1):
            case = reviews.get(event_id, {})
            signals = []
            if event_id in rule_ids:
                signals.append("distance_time_top_50")
            if event_id in forest_ranks:
                signals.append("bounded_isolation_forest_top_50")
            if case.get("label") in TECHNICAL_LABELS:
                signals.append("manual_technical_finding")
            result.append({
                "queue_rank": position,
                **evidence[event_id],
                "bounded_forest_top_rank": forest_ranks.get(event_id),
                "technical_signals": signals,
                "manual_review_id": case.get("review_id"),
                "manual_label": case.get("label", "unreviewed"),
                "manual_reason": case.get("reason"),
            })
        return result

    raw_items = describe(raw_top)
    behavior_items = describe(behavior)
    technical_items = describe(technical)
    raw_ids = set(raw_top)
    technical_ids = set(technical)
    summary = {
        "test_period": "November 2014",
        "split_rows": split_rows,
        "smoothing": {"global_beta": beta, "personal_alpha": alpha},
        "deduplication_key": "to_row (source row of destination session)",
        "merge": "Absolute personal and relative personal ranks alternate, absolute first at each rank.",
        "raw_top_50": dict(Counter(item["manual_label"] for item in raw_items)),
        "behavior_queue": dict(Counter(item["manual_label"] for item in behavior_items)),
        "technical_queue": dict(Counter(item["manual_label"] for item in technical_items)),
        "manual_review_cases_matched": len(reviews),
        "raw_candidates_routed_to_technical": [row for row in raw_top if row in technical_ids],
        "behavior_replacements": [row for row in behavior if row not in raw_ids],
        "manual_label_meanings": {
            "B": "plausible unusual mobility", "G": "distance or timing inconsistency",
            "S": "short tower oscillation", "N": "ordinary or recurrent", "U": "ambiguous evidence",
            "unreviewed": "no saved manual decision",
        },
    }
    return summary, raw_items, behavior_items, technical_items


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sessions", type=Path, help="Source sessions_clean.parquet")
    inputs.add_argument("--transitions", type=Path, help="mobility_transitions.parquet from the first experiment")
    parser.add_argument("--manual-review", type=Path, help="Saved mobility_manual_review_results.json for this snapshot")
    parser.add_argument("--output", required=True, type=Path, help="Directory for final JSON outputs")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="mobility-final-") as temp:
        transitions = args.transitions
        source_sha256 = None
        if args.sessions:
            transitions = Path(temp) / "transitions.parquet"
            with duckdb.connect(config={"memory_limit": "3GB", "threads": 4, "temp_directory": temp}) as connection:
                preparation = audit(connection, args.sessions, date(2014, 10, 12), transitions)
            source_sha256 = preparation["source"]["sha256"]
        with duckdb.connect(config={"memory_limit": "3GB", "threads": 4, "temp_directory": temp}) as connection:
            summary, raw, behavior, technical = assemble_queues(connection, transitions, args.manual_review)
        with transitions.open("rb") as stream:
            summary["transition_input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if source_sha256:
            summary["session_input_sha256"] = source_sha256

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "raw_merged_top50.json", raw)
    write_json(args.output / "behavior_top50.json", behavior)
    write_json(args.output / "technical_queue.json", technical)
    print(json.dumps({name: summary[name] for name in ("raw_top_50", "behavior_queue", "technical_queue")}))


if __name__ == "__main__":
    main()
