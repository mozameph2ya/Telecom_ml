"""Replay October's shortlist on the held-out cards and audit feature selection."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from mobility_benchmark import (BUDGET, SEED, Candidate, Fused, apply_cutoff, binary_metrics,
                                cutoff, cv_parts, estimator_for, fit_supervised, quality, static_models, targets)
from mobility_data import connect
from mobility_features import FEATURE_SETS
from mobility_pipeline import digest, prepare_review
from mobility_review import read, sample

HERE = Path(__file__).resolve().parent
HEADS = ("route", "technical")
BUDGETS = (0.0025, 0.005, 0.01, 0.02, 0.05)
HISTORY_EXTRA = ("audit_destination_recency", "audit_destination_30d", "audit_edge_30d",
                 "audit_destination_hour_surprise")
SEQUENCE_EXTRA = ("audit_two_leg", "audit_distance_ratio", "audit_path_fold", "audit_prior_leg_speed")


def shortlist(run, features, train, labels, weights):
    trials = pd.read_csv(run / "trials.csv").set_index(["task", "trial_id"])
    rows = pd.read_csv(run / "models.csv")
    static = {candidate.id: fitted for candidate, fitted in static_models(features)}
    saved = joblib.load(run / "selected_models.joblib")
    reference = features.loc[features.period.eq("october")].sample(n=2500, random_state=SEED)

    def fit(task, trial_id):
        row = trials.loc[task, trial_id]
        params = json.loads(row.params)
        if trial_id in static:
            return static[trial_id]
        if row.phase == "fusion":
            direct, switch = fit("technical", params["technical_trial"]), fit("switch", params["switch_trial"])
            return Fused(direct, switch, direct.predict(reference), switch.predict(reference), params["penalty"])
        return fit_supervised(Candidate(row.family, row.features, params), train, labels, weights, task)

    for row in rows.loc[rows.task.isin(HEADS)].itertuples(index=False):
        yield row, saved[row.task] if row.selected else fit(row.task, row.trial_id)


def measure(task, reviewed, scores, flags):
    keep = reviewed.label.ne("U").to_numpy()
    labels, weights = reviewed.label.to_numpy()[keep], reviewed.sampling_weight.to_numpy()[keep]
    y = targets(labels, task)
    return {**quality(labels, scores[keep], weights, task), **binary_metrics(y, flags[keep], weights),
            "random_ap": np.average(y, weights=weights), "all_reviewed_alerts": int(flags.sum()),
            "unclear_alerts": int(np.sum(flags & ~keep))}


def sensitivity(task, reviewed, scores, flags):
    weights = reviewed.sampling_weight.to_numpy()
    labels = reviewed.label.to_numpy()
    y = targets(labels, task).astype(bool)
    u = labels == "U"
    positive_w = weights[y].sum()
    hit_w = weights[y & flags].sum()
    unclear_hit_w = weights[u & flags].sum()
    alarm_w = weights[flags].sum()
    heaviest = np.argmax(np.where(y, weights, -1))
    keep = np.arange(len(y)) != heaviest
    rng = np.random.default_rng(SEED)
    groups = list(reviewed.groupby("stratum", sort=True).indices.values())
    replicas = []
    for _ in range(800):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        report = measure(task, reviewed.iloc[idx], scores[idx], flags[idx])
        replicas.append([report[k] for k in ("ap", "objective", "precision", "recall")])
    bounds = np.nanquantile(np.asarray(replicas), (.025, .975), axis=0)
    return {"task": task, "decided_n_eff": weights[~u].sum() ** 2 / np.sum(weights[~u] ** 2),
            "positives_n_eff": positive_w ** 2 / np.sum(weights[y] ** 2),
            "heaviest_positive_share": weights[heaviest] / positive_w,
            "recall_without_heaviest": measure(task, reviewed.iloc[keep], scores[keep], flags[keep])["recall"],
            "precision_if_unclear_neg": hit_w / alarm_w,
            "precision_if_unclear_pos": (hit_w + unclear_hit_w) / alarm_w,
            "recall_unclear_low": hit_w / (positive_w + weights[u & ~flags].sum()),
            "recall_unclear_high": (hit_w + unclear_hit_w) / (positive_w + unclear_hit_w),
            **{f"{name}_{side}": bounds[i, j] for i, side in enumerate(("low", "high"))
               for j, name in enumerate(("ap", "objective", "precision", "recall"))}}


def compare(run, features, train, labels, weights, reviewed):
    manifest = read(run / "manifest.json")
    oct_frame = features.loc[features.period.eq("october")]
    nov_frame = features.loc[features.period.eq("november")].set_index("to_row", drop=False)
    sampled = nov_frame.loc[reviewed.to_row]
    ids_oct, ids_nov, ids_sample = (frame.to_row.to_numpy() for frame in (oct_frame, nov_frame, sampled))
    positions = nov_frame.index.get_indexer(ids_sample)
    results, frontiers, uncertainty = [], [], []
    for row, model in shortlist(run, features, train, labels, weights):
        oct_scores, nov_scores = model.predict(oct_frame), model.predict(nov_frame)
        scores = nov_scores[positions]
        october_border = cutoff(oct_scores, ids_oct)
        at_october = apply_cutoff(scores, ids_sample, october_border)
        november_border = cutoff(nov_scores, ids_nov)
        at_quota = apply_cutoff(scores, ids_sample, november_border)
        report = measure(row.task, reviewed, scores, at_october)
        quota_report = measure(row.task, reviewed, scores, at_quota)
        results.append({"task": row.task, "family": row.family, "features": row.features, "trial_id": row.trial_id,
                        "selected": row.selected, "cv_objective": row.cv_objective, "pilot_objective": row.pilot_objective,
                        **report, "november_alerts": int(apply_cutoff(nov_scores, ids_nov, october_border).sum()),
                        **{f"quota_{k}": quota_report[k] for k in
                           ("precision", "recall", "reviewed_hits", "all_reviewed_alerts", "unclear_alerts")}})
        if row.selected:
            if list(october_border) != manifest["winners"][row.task]["cutoff"]:
                raise ValueError("Audit did not reproduce the frozen policy")
            uncertainty.append(sensitivity(row.task, reviewed, scores, at_october))
            for budget in BUDGETS:
                border = cutoff(oct_scores, ids_oct, budget)
                flags = apply_cutoff(scores, ids_sample, border)
                frontier = measure(row.task, reviewed, scores, flags)
                frontiers.append({"task": row.task, "october_budget": budget,
                                  "alerts_november": int(apply_cutoff(nov_scores, ids_nov, border).sum()),
                                  **frontier})
    return map(pd.DataFrame, (results, frontiers, uncertainty))


def extra_features(db, run, train):
    db.register("audit_rows", train[["to_row"]])
    return db.execute('''
        WITH previous AS (
            SELECT user_id, to_row, from_row, from_latitude, from_longitude, to_latitude, to_longitude,
                   to_start, elapsed_seconds, distance_km,
                   lag(to_row) OVER seq AS prev_row,
                   lag(from_latitude) OVER seq AS prev_origin_lat,
                   lag(from_longitude) OVER seq AS prev_origin_lon,
                   lag(distance_km) OVER seq AS prev_distance,
                   lag(elapsed_seconds) OVER seq AS prev_span
            FROM read_parquet(?)
            WHERE usable_for_initial_baseline
              AND to_start >= DATE '2014-06-01' AND to_start < DATE '2014-11-01'
            WINDOW seq AS (PARTITION BY user_id ORDER BY to_start, to_row)
        ), picked AS (
            SELECT *, floor(extract(hour FROM to_start) / 3)::INT AS hour_bin
            FROM previous SEMI JOIN audit_rows USING(to_row)
        ), history AS (
            SELECT user_id, from_latitude, from_longitude, to_latitude, to_longitude, to_start,
                   floor(extract(hour FROM to_start) / 3)::INT AS hour_bin
            FROM previous
            WHERE to_start < DATE '2014-10-01'
        ), counts AS (
            SELECT p.to_row, max(h.to_start) AS last_arrival, count(h.to_start) AS visits,
                   count(h.to_start) FILTER (WHERE p.hour_bin = h.hour_bin) AS same_hour,
                   count(h.to_start) FILTER (WHERE h.to_start >= DATE '2014-09-01') AS recent,
                   count(h.to_start) FILTER (WHERE h.to_start >= DATE '2014-09-01'
                            AND h.from_latitude = p.from_latitude AND h.from_longitude = p.from_longitude) AS recent_edge
            FROM picked p LEFT JOIN history h ON p.user_id = h.user_id
              AND p.to_latitude = h.to_latitude AND p.to_longitude = h.to_longitude
            GROUP BY p.to_row
        ), geometry AS (
            SELECT p.*, from_row = prev_row AS two_leg,
                   12742.0176 * asin(sqrt(least(1.0,
                       pow(sin(radians(to_latitude - prev_origin_lat) / 2), 2)
                       + cos(radians(prev_origin_lat)) * cos(radians(to_latitude))
                       * pow(sin(radians(to_longitude - prev_origin_lon) / 2), 2)))) AS displacement
            FROM picked p
        )
        SELECT g.to_row,
               ln(1 + coalesce(epoch(g.to_start - c.last_arrival) / 86400, 160)) AS audit_destination_recency,
               ln(1 + c.recent) AS audit_destination_30d,
               ln(1 + c.recent_edge) AS audit_edge_30d,
               -ln((c.same_hour + 1.0) / (c.visits + 8.0)) AS audit_destination_hour_surprise,
               coalesce(g.two_leg, false)::INT AS audit_two_leg,
               CASE WHEN g.two_leg THEN ln((0.1 + g.distance_km) / (0.1 + g.prev_distance)) ELSE 0 END AS audit_distance_ratio,
               CASE WHEN g.two_leg THEN least(1.0, g.displacement / greatest(0.001, g.distance_km + g.prev_distance))
                    ELSE 1 END AS audit_path_fold,
               CASE WHEN g.two_leg THEN ln(1 + 3600 * g.prev_distance / greatest(g.prev_span, 3))
                    ELSE 0 END AS audit_prior_leg_speed
        FROM geometry g JOIN counts c USING(to_row)
    ''', [str(run / "transitions.parquet")]).fetchdf()


def feature_audit(run, train, labels, weights):
    with connect(run) as db:
        added = extra_features(db, run, train)
    observed = train.join(added.set_index("to_row"), on="to_row", validate="one_to_one")
    manifest = read(run / "manifest.json")
    records, selected = [], []
    for task in HEADS:
        winner = manifest["winners"][task]
        base = FEATURE_SETS[winner["block"]]
        extended = base + HISTORY_EXTRA + SEQUENCE_EXTRA
        y = targets(labels, task)
        approaches = {"current": base, "history+": base + HISTORY_EXTRA, "sequence+": base + SEQUENCE_EXTRA,
                      "all extended": extended, "top 8": extended, "top 12": extended}
        oof = {method: np.full(len(y), np.nan) for method in approaches}
        used = {method: Counter() for method in ("top 8", "top 12")}

        def fit(indices, cols):
            fit_y, fit_w = y[indices], weights[indices]
            balanced = fit_w / np.bincount(fit_y, weights=fit_w)[fit_y] * (len(fit_y) / 2)
            model = estimator_for(winner["family"], winner["params"])
            return model.fit(observed.iloc[indices].loc[:, list(cols)].to_numpy(), fit_y, sample_weight=balanced)

        for fit_idx, valid_idx in cv_parts(observed, labels):
            full = fit(fit_idx, extended)
            rank = sorted(zip(extended, full.feature_importances_), key=lambda item: (-item[1], item[0]))
            for method, cols in approaches.items():
                if method in used:
                    cols = tuple(name for name, _ in rank[:int(method.split()[-1])])
                    used[method].update(cols)
                model = full if method == "all extended" else fit(fit_idx, cols)
                oof[method][valid_idx] = model.predict_proba(observed.iloc[valid_idx].loc[:, list(cols)].to_numpy())[:, 1]
        for method, scores in oof.items():
            assert np.isfinite(scores).all()
            records.append({"task": task, "family": winner["family"], "experiment": method,
                            **quality(labels, scores, weights, task)})
        for method, counts in used.items():
            selected.extend({"task": task, "experiment": method, "feature": feature, "selected_folds": count}
                            for feature, count in counts.most_common())
    return pd.DataFrame(records), pd.DataFrame(selected)


def audit_run(run, sessions, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mobility-audit-") as tmp:
        scratch = Path(tmp)
        sample(run, sessions, scratch, HERE / "previous_november_rows.csv")
        reviewed = pd.read_csv(scratch / "assignment.csv", float_precision="round_trip")[["review_id", "to_row", "stratum", "sampling_weight"]]
        labels = pd.read_csv(HERE / "fresh_review_labels.csv")
        reviewed = reviewed.merge(labels, on=["review_id", "to_row"], validate="one_to_one")
        if len(reviewed) != len(labels) or len(reviewed) != read(scratch / "sampling.json")["reviewed"]:
            raise ValueError("Fresh review IDs do not match the chosen cards")
        with connect(scratch) as db:
            features = db.execute("SELECT * FROM read_parquet(?) ORDER BY period, to_row",
                                  [str(run / "features.parquet")]).fetchdf()
    _, calibration, _ = prepare_review(features, HERE / "review_labels.csv")
    train = features.loc[calibration.row_index]
    labels, weights = calibration.label.to_numpy(), calibration.sampling_weight.to_numpy()
    print("Replaying frozen October shortlist", flush=True)
    evaluations, budgets, uncertainty = compare(run, features, train, labels, weights, reviewed)
    print("Checking new features and fold-local feature selection in October", flush=True)
    october, selected = feature_audit(run, train, labels, weights)
    output = {"november_models": evaluations, "budget_sensitivity": budgets, "audit_uncertainty": uncertainty,
              "october_features": october, "feature_selection": selected}
    for name, table in output.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    signature = {"run_id": run.name, "audit_sha256": digest(Path(__file__)),
                 "fresh_labels_sha256": digest(HERE / "fresh_review_labels.csv")}
    (destination / "audit_manifest.json").write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
    print(destination, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--sessions", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    audit_run(args.run.resolve(), args.sessions.resolve(), args.output.resolve())
