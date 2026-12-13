# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb==1.4.3", "scikit-learn==1.8.0", "numpy==2.5.5", "scipy==1.18.1", "joblib==1.6.0"]
# ///

"""Blind stratified validation of the frozen automatic November predictions."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mobility_manual_review import LABELS, collect_blind_cases, database, load_annotations, write_json
from mobility_markov import make_splits, prepare_markov_scores
from mobility_transition_audit import query_rows


SALT = "mobility-fresh-validation-v1"
QUOTAS = {"route_alert": 50, "technical_alert": 50, "no_alert": 200}
ANY_ANOMALY = {"B", "G", "S"}


def sample(predictions, transitions, sessions, prior_review, output):
    previous_rows = [item["to_row"] for item in json.loads(prior_review.read_text(encoding="utf-8"))["cases"]]
    with TemporaryDirectory(prefix="mobility-validation-") as spill, database(spill) as connection:
        connection.execute("""
            CREATE TEMP TABLE fresh_population AS
            SELECT to_row, predicted_type, CASE
                WHEN predicted_anomaly = 0 THEN 'no_alert'
                WHEN predicted_type IN ('unusual_personal_route', 'rare_route_without_personal_history')
                    THEN 'route_alert'
                ELSE 'technical_alert' END AS stratum
            FROM read_parquet(?) WHERE predicted_anomaly IS NOT NULL
                AND to_row NOT IN (SELECT unnest(?::BIGINT[]))
        """, [str(predictions), previous_rows])
        population = dict(connection.execute("SELECT stratum, count(*) FROM fresh_population GROUP BY stratum").fetchall())
        selected = []
        for stratum, quota in QUOTAS.items():
            if population.get(stratum, 0) < quota:
                raise ValueError(f"Insufficient fresh candidates in {stratum}")
            chosen = connection.execute("""
                SELECT to_row, predicted_type, stratum FROM fresh_population WHERE stratum = ?
                ORDER BY md5(concat(?, '/sample/', to_row)), to_row LIMIT ?
            """, [stratum, SALT, quota]).fetchall()
            selected.extend(chosen)
        selected.sort(key=lambda row: hashlib.sha256(f"{SALT}/blind/{row[0]}".encode()).digest())
        ordered_ids = [row[0] for row in selected]

        # Reviewers see past frequencies and session context, with scores and nominations withheld.
        make_splits(connection, transitions)
        prepare_markov_scores(connection)
        connection.execute("CREATE TEMP VIEW compared_test AS SELECT * FROM scored_test")
        blind_cases = collect_blind_cases(connection, sessions, ordered_ids)

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "blind_cases.json", blind_cases)
    with predictions.open("rb") as stream:
        predictions_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(output / "assignment.json", {
        "predictions_sha256": predictions_sha256, "sampling_salt": SALT,
        "population_by_stratum": population, "quotas": QUOTAS,
        "cases": [{"review_id": i, "to_row": row, "predicted_type": kind, "stratum": stratum}
                  for i, (row, kind, stratum) in enumerate(selected, start=1)],
    })
    print(f"Prepared {len(blind_cases)} blind cases. Score after sealing the annotations.")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(cases, positive_labels, positive_strata):
    tp = fp = tn = fn = unclear_positive = unclear_negative = 0.0
    for case in cases:
        predicted_positive = case["stratum"] in positive_strata
        expected = case["label"]
        weight = case["sampling_weight"]
        if expected == "U":
            if predicted_positive:
                unclear_positive += weight
            else:
                unclear_negative += weight
        elif expected in positive_labels:
            if predicted_positive:
                tp += weight
            else:
                fn += weight
        elif predicted_positive:
            fp += weight
        else:
            tn += weight

    return {
        "weighted_counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                            "unclear_in_positive": unclear_positive, "unclear_in_negative": unclear_negative},
        "on_decided_cases": {
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "false_omission_rate": ratio(fn, fn + tn),
        },
        "sensitivity_to_unclear_labels": {
            "precision": [ratio(tp, tp + fp + unclear_positive),
                          ratio(tp + unclear_positive, tp + fp + unclear_positive)],
            "recall": [ratio(tp, tp + fn + unclear_negative),
                       ratio(tp + unclear_positive, tp + unclear_positive + fn)],
            "f1": [ratio(2 * tp, 2 * tp + fp + unclear_positive + fn + unclear_negative),
                   ratio(2 * (tp + unclear_positive), 2 * (tp + unclear_positive) + fp + fn)],
        },
    }


def score(directory, annotations_path, output):
    blind = json.loads((directory / "blind_cases.json").read_text(encoding="utf-8"))
    annotations = load_annotations(blind, annotations_path)
    assignment = json.loads((directory / "assignment.json").read_text(encoding="utf-8"))
    by_id = {item["review_id"]: item for item in assignment["cases"]}
    if len(by_id) != len(blind):
        raise ValueError("Blind cases and sampling assignment have different sizes")
    cases = []
    for case in blind:
        review_id = case["review_id"]
        selected = by_id[review_id]
        if case["to_row"] != selected["to_row"]:
            raise ValueError(f"Sampling assignment differs for case {review_id}")
        stratum = selected["stratum"]
        weight = assignment["population_by_stratum"][stratum] / assignment["quotas"][stratum]
        cases.append({**case, **annotations[review_id], **selected, "sampling_weight": weight})
    counts = {name: {label: sum(case["stratum"] == name and case["label"] == label for case in cases)
                     for label in LABELS} for name in assignment["quotas"]}
    if any(sum(counts[name].values()) != quota for name, quota in assignment["quotas"].items()):
        raise ValueError("Review counts differ from preselected quotas")
    write_json(output, {
        **{key: value for key, value in assignment.items() if key != "cases"},
        "reviewers": 1,
        "rubric": LABELS,
        "label_counts_by_stratum": counts,
        "all_alerts": metrics(cases, ANY_ANOMALY, {"route_alert", "technical_alert"}),
        "mobility_only": metrics(cases, {"B"}, {"route_alert"}),
        "cases": cases,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sampler = commands.add_parser("sample")
    sampler.add_argument("predictions", type=Path)
    sampler.add_argument("transitions", type=Path)
    sampler.add_argument("sessions", type=Path)
    sampler.add_argument("prior_review", type=Path)
    sampler.add_argument("output", type=Path)
    scorer = commands.add_parser("score")
    scorer.add_argument("directory", type=Path)
    scorer.add_argument("annotations", type=Path)
    scorer.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.predictions, args.transitions, args.sessions, args.prior_review, args.output)
    else:
        score(args.directory, args.annotations, args.output)


if __name__ == "__main__":
    main()
