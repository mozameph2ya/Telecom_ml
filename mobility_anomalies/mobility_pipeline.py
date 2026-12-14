"""Run the standalone study and export a versioned pair of anomaly scores."""

import argparse
from datetime import date
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mobility_benchmark import (BUDGET, SEED, STUDY_VERSION, apply_cutoff, cutoff, evaluate_frame,
                                fit_supervised, index_reviews, quality, run_search, targets)
from mobility_data import audit, connect, daily_sessions, verify_source
from mobility_features import FEATURE_SETS, build_features

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("mobility_data.py", "mobility_features.py", "mobility_benchmark.py", "mobility_pipeline.py")
DEPENDENCIES = ("duckdb", "pandas", "numpy", "scikit-learn", "catboost", "lightgbm", "xgboost", "joblib")
BENCHMARK_REVISION = "october-calibration-and-retrospective-november-pilot"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, body):
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def new_manifest(sessions, labels):
    snapshot = {"version": STUDY_VERSION, "source_sha256": verify_source(sessions), "labels_sha256": digest(labels),
                "sources": {name: digest(HERE / name) for name in SOURCE_FILES},
                "packages": {name: version(name) for name in DEPENDENCIES},
                "benchmark": BENCHMARK_REVISION, "seed": SEED, "alert_budget_per_head": BUDGET,
                "selection": {"route": "weighted AP(B)", "technical": "mean AP(G vs B/N), AP(S vs B/N)",
                              "switch": "weighted AP(S) for a specialist"},
                "feature_sets": FEATURE_SETS, "dates": {"history": "June–September 2014",
                              "lof_iforest_fit": "September 2014 using June–August history",
                              "supervised_selection": "October 2014 grouped OOF by subscriber", "pilot": "November 2014"}}
    run = hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
    return {"run_id": f"v{STUDY_VERSION}-{run}", **snapshot}


def build_input(sessions, path):
    transitions, features = path / "transitions.parquet", path / "features.parquet"
    with connect(path) as db:
        audit_report = audit(db, sessions, date(2014, 10, 12), transitions)
        daily_sessions(db, sessions).to_csv(path / "daily.csv", index=False)
        geo = db.execute('''
            SELECT distance_km, elapsed_seconds, seconds_after_previous_end
            FROM read_parquet(?) WHERE usable_for_initial_baseline
            ORDER BY hash(to_row) LIMIT 35000
        ''', [str(transitions)]).fetchdf()
        geo.to_csv(path / "eda_geometry.csv", index=False)
    with connect(path) as db:
        build_features(db, transitions, features)
        frame = db.execute("SELECT * FROM read_parquet(?) ORDER BY period, to_row", [str(features)]).fetchdf()
    pd.DataFrame(audit_report["changed_location_pairs_by_month"]).to_csv(path / "coverage.csv", index=False)
    write_json(path / "audit.json", audit_report)
    return frame


def prepare_review(features, labels_path):
    all_labels = index_reviews(features, pd.read_csv(labels_path))
    calibration = all_labels.loc[all_labels["review_month"].eq("october") & all_labels["label"].ne("U")].copy()
    pilot = all_labels.loc[all_labels["review_month"].eq("november") & all_labels["label"].ne("U")].copy()
    if len(calibration) != 151 or len(pilot) != 154:
        raise ValueError("Expected the fixed October/November pilot cohorts")
    return all_labels, calibration, pilot


def chosen_summary(shortlist, features, calibration, pilot):
    oct_frame, nov_frame = [features.loc[features["period"].eq(period)] for period in ("october", "november")]
    train = features.loc[calibration["row_index"]]
    test = features.loc[pilot["row_index"]]
    labels, weights = calibration["label"].to_numpy(), calibration["sampling_weight"].to_numpy()
    y_pilot, w_pilot = pilot["label"].to_numpy(), pilot["sampling_weight"].to_numpy()
    ids_oct, ids_nov = oct_frame["to_row"].to_numpy(), nov_frame["to_row"].to_numpy()
    winners, table = {}, []
    for task, choices in shortlist.items():
        top = max(choices.values(), key=lambda entry: entry[0]["objective"])[1].id
        for family, (row, candidate, model) in choices.items():
            model = model or fit_supervised(candidate, train, labels, weights, task)
            pilot_scores = model.predict(test)
            reference = quality(y_pilot, pilot_scores, w_pilot, task)
            selected = candidate.id == top
            table.append({"task": task, "family": family, "features": candidate.block, "trial_id": candidate.id,
                          "cv_objective": row["objective"], "cv_ap": row["ap"], "fold_std": row["fold_std"],
                          "pilot_objective": reference["objective"], "pilot_ap": reference["ap"],
                          "pilot_ap_geometry": reference["ap_geometry"], "pilot_ap_switch": reference["ap_switch"],
                          "pilot_auc": roc_auc_score(targets(y_pilot, task), pilot_scores, sample_weight=w_pilot),
                          "selected": selected})
            if selected:
                scores_oct, scores_nov = model.predict(oct_frame), model.predict(nov_frame)
                boundary = cutoff(scores_oct, ids_oct)
                ranked = pd.DataFrame({"score": scores_nov}, index=nov_frame.index)
                flags = apply_cutoff(scores_nov, ids_nov, boundary)
                ranked["flag"] = flags
                pilot_policy = evaluate_frame(ranked, pilot, task, boundary)
                winners[task] = {"model": model, "metadata": {"family": family, "block": candidate.block,
                                 "trial_id": candidate.id, "params": candidate.params, "cv_objective": row["objective"],
                                 "cv_ap": row["ap"], "pilot_ap": reference["ap"], "cutoff": list(boundary),
                                 "alerts_october": int(apply_cutoff(scores_oct, ids_oct, boundary).sum()),
                                 "alerts_november": int(flags.sum()), "pilot_policy": {
                                     k: (None if pd.isna(v) else v) for k, v in pilot_policy.items()}}, "scores": ranked}
    return pd.DataFrame(table), winners


def save_predictions(path, features, winners):
    nov = features.loc[features["period"].eq("november"), ["to_row", "distance_km", "elapsed_seconds", "gap_seconds",
                                                           "return_5m", "return_15m", "switches_2m"]].copy()
    for key, result in winners.items():
        nov[f"{key}_score"] = result["scores"]["score"]
        nov[f"{key}_flag"] = result["scores"]["flag"]
    assert nov["to_row"].is_unique and len(nov) == 305222
    with connect(path) as db:
        db.register("selected", nov)
        db.execute('''
            CREATE TEMP TABLE prediction_rows AS
            SELECT '2014-11' AS period, trans.to_row, trans.to_start, NOT trans.usable_for_initial_baseline AS abstained,
                   selected.* EXCLUDE(to_row), CASE
                     WHEN NOT trans.usable_for_initial_baseline THEN 'insufficient_data'
                     WHEN selected.route_flag AND selected.technical_flag THEN 'both'
                     WHEN selected.technical_flag THEN 'technical'
                     WHEN selected.route_flag THEN 'route'
                     ELSE 'no_alert' END AS alert_type
            FROM read_parquet(?) trans LEFT JOIN selected USING(to_row)
            WHERE trans.to_start >= DATE '2014-11-01' AND trans.to_start < DATE '2014-12-01'
        ''', [str(path / "transitions.parquet")])
        out = path / "predictions_november.parquet"
        db.sql("SELECT * FROM prediction_rows ORDER BY to_row").write_parquet(str(out), compression="zstd")
        return dict(db.execute("SELECT alert_type, count(*) FROM prediction_rows GROUP BY alert_type").fetchall())


def execute(sessions, runs, labels):
    manifest = new_manifest(sessions, labels)
    output = runs / manifest["run_id"]
    if (output / "manifest.json").is_file():
        print(output)
        return output
    runs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="build-", dir=runs) as tmp:
        path = Path(tmp)
        print("Preparing point-in-time features", flush=True)
        features = build_input(sessions, path)
        all_labels, calibration, pilot = prepare_review(features, labels)
        trials, shortlist = run_search(features, calibration)
        trials.to_csv(path / "trials.csv", index=False)
        table, winners = chosen_summary(shortlist, features, calibration, pilot)
        table.to_csv(path / "models.csv", index=False)
        for name, data in (("pilot", pilot), ("calibration", calibration)):
            print(f"{name}: {len(data)} decided cards", flush=True)
        manifest["label_counts"] = pd.crosstab(all_labels["review_month"], all_labels["label"]).to_dict(orient="index")
        manifest["transitions"] = features.groupby("period").size().to_dict()
        manifest["trials"] = len(trials)
        manifest["output_counts"] = save_predictions(path, features, winners)
        manifest["winners"] = {key: value["metadata"] for key, value in winners.items()}
        joblib.dump({key: value["model"] for key, value in winners.items()}, path / "selected_models.joblib", compress=3)
        write_json(path / "manifest.json", manifest)
        if output.exists():
            raise RuntimeError("Output already exists, refusing to replace its artifacts")
        path.rename(output)
    print(output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--labels", type=Path, default=HERE / "review_labels.csv")
    options = parser.parse_args()
    execute(options.sessions.resolve(), options.runs.resolve(), options.labels.resolve())


if __name__ == "__main__":
    main()
