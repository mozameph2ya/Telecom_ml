"""Draw and score a fresh blind review after the two-head policy has been frozen."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from mobility_benchmark import apply_cutoff, binary_metrics, cutoff, quality, targets
from mobility_data import connect, verify_source

HERE = Path(__file__).resolve().parent
QUOTAS = {"switch_priority": 22, "technical_priority": 23, "route_priority": 25,
          "next_alerts": 20, "quiet": 55}
SALT = "mobility-independent-review-v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, default=str, indent=2) + "\n", encoding="utf-8")


def distance(a, b):
    lat, other_lat = map(math.radians, (a[0], b[0]))
    lon_delta = math.radians(a[1] - b[1])
    value = math.sin((lat - other_lat) / 2) ** 2 + math.cos(lat) * math.cos(other_lat) * math.sin(lon_delta / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(min(1.0, value)))


def timeline_entry(row, a, b):
    point = row[1:3]
    if any(pd.isna(item) for item in point):
        site = "?"
    elif point == a:
        site = "A"
    elif point == b:
        site = "B"
    else:
        da, db = distance(point, a), distance(point, b)
        site = ("a" if da < db else "b") if min(da, db) <= 2 else "x"
    return [site, int(row[0]), int(row[3]) if pd.notna(row[3]) else None]


def context(db, run, sessions, chosen):
    db.register("chosen_ids", chosen[["to_row"]])
    db.execute('''
        CREATE TEMP TABLE selected AS SELECT * FROM read_parquet(?) SEMI JOIN chosen_ids USING(to_row);
    ''', [str(run / "transitions.parquet")])
    db.execute('''
        CREATE TEMP TABLE visits AS
        SELECT file_row_number AS source_row, "user id" AS user_id, "start time" AS started,
               "end time" AS ended, latitude, longitude,
               row_number() OVER (PARTITION BY "user id" ORDER BY "start time", file_row_number) AS step
        FROM read_parquet(?, file_row_number = true)
        WHERE "user id" IN (SELECT DISTINCT user_id FROM selected)
    ''', [str(sessions)])
    transitions = str(run / "transitions.parquet")
    db.execute('''
        CREATE TEMP TABLE history AS SELECT * FROM read_parquet(?)
        WHERE usable_for_initial_baseline AND to_start >= DATE '2014-06-01' AND to_start < DATE '2014-10-01'
          AND user_id IN (SELECT DISTINCT user_id FROM selected)
    ''', [transitions])
    core = db.sql('''
        WITH typical AS (SELECT user_id, median(distance_km) AS typical_km, count(*) AS history_size
                         FROM history WHERE distance_km <= 100 AND elapsed_seconds < 86400 GROUP BY user_id),
        historical AS (
            SELECT s.to_row, count(h.to_row) AS at_origin,
                   count(h.to_row) FILTER (WHERE h.to_latitude=s.to_latitude AND h.to_longitude=s.to_longitude) AS same_edge
            FROM selected s LEFT JOIN history h ON s.user_id=h.user_id AND h.from_latitude=s.from_latitude
              AND h.from_longitude=s.from_longitude GROUP BY s.to_row
        )
        SELECT s.to_row, s.distance_km, s.elapsed_seconds, s.seconds_after_previous_end AS gap_seconds,
               s.from_latitude, s.from_longitude, s.to_latitude, s.to_longitude,
               typical.typical_km, typical.history_size, historical.at_origin, historical.same_edge
        FROM selected s LEFT JOIN typical USING(user_id) JOIN historical USING(to_row)
    ''').fetchdf().set_index("to_row")
    raw = db.sql('''
        SELECT s.to_row, epoch(neighbor.started - s.to_start) AS offset_seconds, neighbor.latitude, neighbor.longitude,
               epoch(neighbor.ended - neighbor.started) AS duration
        FROM selected AS s JOIN visits AS anchor ON s.to_row = anchor.source_row
        JOIN visits AS neighbor ON anchor.user_id = neighbor.user_id AND neighbor.step BETWEEN anchor.step - 4 AND anchor.step + 4
        ORDER BY s.to_row, neighbor.step
    ''').fetchdf()
    surrounding = {key: group.drop(columns="to_row").itertuples(index=False, name=None) for key, group in raw.groupby("to_row")}
    cards = []
    for index, key in enumerate(chosen["to_row"], 1):
        item = core.loc[key]
        a, b = (item.from_latitude, item.from_longitude), (item.to_latitude, item.to_longitude)
        cards.append({"review_id": index, "distance_km": round(item.distance_km, 2),
                      "elapsed_s": int(item.elapsed_seconds), "gap_s": int(item.gap_seconds),
                      "typical_km": round(item.typical_km, 2) if pd.notna(item.typical_km) else None,
                      "profile_size": int(item.history_size) if pd.notna(item.history_size) else 0,
                      "edge_history": [int(item.same_edge), int(item.at_origin)],
                      "timeline": [timeline_entry(row, a, b) for row in surrounding[key]]})
    return cards


def sample(run, sessions, destination, excluded):
    verify_source(sessions)
    manifest = read(run / "manifest.json")
    destination.mkdir(parents=True, exist_ok=True)
    with connect(destination) as db:
        pool = db.execute('''SELECT to_row, route_score, technical_score, switch_score,
                                 route_flag, technical_flag, switch_flag
                             FROM read_parquet(?) WHERE NOT abstained ORDER BY to_row''',
                          [str(run / "predictions_november.parquet")]).fetchdf()
        route_limit, tech_limit = pool["route_score"].quantile(0.95), pool["technical_score"].quantile(0.95)
        pool["stratum"] = np.select([pool["switch_flag"], pool["technical_flag"], pool["route_flag"],
                                   pool["route_score"].gt(route_limit) | pool["technical_score"].gt(tech_limit)],
                                  list(QUOTAS)[:4], default="quiet")
        pool = pool.loc[~pool["to_row"].isin(pd.read_csv(excluded)["to_row"])].copy()
        groups = pool["stratum"].value_counts().to_dict()
        if set(groups) != set(QUOTAS):
            raise ValueError(f"A proposed stratum is empty: {groups}")
        chosen = []
        for group, n in QUOTAS.items():
            table = pool.loc[pool["stratum"].eq(group)]
            n = min(n, len(table))
            order = table["to_row"].map(lambda value: hashlib.sha256(f"{SALT}/pick/{value}".encode()).hexdigest())
            chosen.append(table.loc[order.sort_values().head(n).index].assign(sampling_weight=len(table) / n))
        selection = pd.concat(chosen)
        mixed = selection["to_row"].map(lambda value: hashlib.sha256(f"{SALT}/blind/{value}".encode()).hexdigest())
        selection = selection.loc[mixed.sort_values().index].reset_index(drop=True)
        cards = context(db, run, sessions, selection)
    selection.insert(0, "review_id", range(1, len(selection) + 1))
    selection.to_csv(destination / "assignment.csv", index=False)
    dump(destination / "blind_cases.json", cards)
    dump(destination / "sampling.json", {"run_id": manifest["run_id"], "salt": SALT, "population": groups,
                                         "quotas": selection["stratum"].value_counts().to_dict(),
                                         "excluded": len(pd.read_csv(excluded)), "reviewed": len(cards)})
    print(f"Prepared {len(cards)} blinded cards")


def score(run, directory, labels_path, output):
    manifest = read(run / "manifest.json")
    sampling = read(directory / "sampling.json")
    if sampling["run_id"] != manifest["run_id"]:
        raise ValueError("The blind sample belongs to another frozen policy")
    assigned = pd.read_csv(directory / "assignment.csv", float_precision="round_trip")
    labels = pd.read_csv(labels_path)
    if not assigned["review_id"].is_unique or not labels["review_id"].is_unique or set(assigned.review_id) != set(labels.review_id):
        raise ValueError("Every sampled card needs one decision")
    merged = assigned.merge(labels, on=["review_id", "to_row"], validate="one_to_one")
    if len(merged) != len(assigned) or not merged["label"].isin(list("BGSNU")).all():
        raise ValueError("Review labels must match the original card IDs and row numbers")
    valid = merged.loc[merged["label"].ne("U")]
    y, w = valid["label"].to_numpy(), valid["sampling_weight"].to_numpy()
    metrics, reference = {}, {}
    refs = {"route": "personal_score", "technical": "rule_score", "switch": "rapid_return"}
    with connect(directory) as db:
        db.register("reviewed_rows", merged[["to_row"]])
        columns = ", ".join(refs.values())
        ref_oct = db.execute(f"SELECT to_row, {columns} FROM read_parquet(?) WHERE period = 'october'",
                             [str(run / "features.parquet")]).fetchdf()
        ref_sample = db.execute(f"SELECT to_row, {columns} FROM read_parquet(?) SEMI JOIN reviewed_rows USING(to_row)",
                                [str(run / "features.parquet")]).fetchdf().set_index("to_row").loc[valid.to_row]
    for task in ("route", "technical", "switch"):
        scores = valid[f"{task}_score"].to_numpy()
        flags = apply_cutoff(scores, valid["to_row"].to_numpy(), manifest["winners"][task]["cutoff"])
        if not np.array_equal(flags, valid[f"{task}_flag"].to_numpy()):
            raise ValueError("The saved alerts differ from the frozen budget policy")
        alerted = merged[f"{task}_flag"].astype(bool)
        result = {**quality(y, scores, w, task), **binary_metrics(targets(y, task), flags, w),
                  "positives": int(targets(y, task).sum()), "all_reviewed_alerts": int(alerted.sum()),
                  "unclear_alerts": int((alerted & merged["label"].eq("U")).sum())}
        for label in ("B", "G", "S"):
            result[f"flagged_{label}"] = int(((y == label) & flags).sum())
        metrics[task] = {k: None if pd.isna(v) else v for k, v in result.items()}
        ref_score = ref_sample[refs[task]].to_numpy(dtype=float)
        ref_border = cutoff(ref_oct[refs[task]].to_numpy(dtype=float), ref_oct["to_row"].to_numpy())
        ref_flags = apply_cutoff(ref_score, valid["to_row"].to_numpy(), ref_border)
        ref_result = {"feature": refs[task], **quality(y, ref_score, w, task), **binary_metrics(targets(y, task), ref_flags, w),
                      "hits_S": int(((y == "S") & ref_flags).sum())}
        reference[task] = {k: None if pd.isna(v) else v for k, v in ref_result.items()}
    dump(output, {"sampling": sampling, "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
                  "reviewer_count": 1, "cards_by_label": merged.label.value_counts().to_dict(),
                  "labels_by_stratum": pd.crosstab(merged.stratum, merged.label).to_dict(orient="index"),
                  "metrics": metrics, "reference": reference})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    draw = sub.add_parser("sample")
    calculate = sub.add_parser("score")
    for command in (draw, calculate):
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--directory", type=Path, required=True)
    draw.add_argument("--sessions", type=Path, required=True)
    draw.add_argument("--exclude", type=Path, default=HERE / "previous_november_rows.csv")
    calculate.add_argument("--labels", type=Path, required=True)
    calculate.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.action == "sample":
        sample(opts.run, opts.sessions, opts.directory, opts.exclude)
    else:
        score(opts.run, opts.directory, opts.labels, opts.output)


if __name__ == "__main__":
    main()
