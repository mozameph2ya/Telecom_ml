"""Select configurations by daily Precision@10 and check them on disjoint November cards."""

import argparse
from hashlib import sha256
from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from mobility_benchmark import SEED, Candidate, fit_supervised, tie_key
from mobility_business import PER_DAY, confirmed, interview
from mobility_data import connect, verify_source
from mobility_pipeline import digest, prepare_review
from mobility_review import dump, read

HERE = Path(__file__).resolve().parent
HEADS = ("route", "technical")
TAGS = {"route": "B", "technical": "T"}
FAMILIES = ("CatBoost", "XGBoost", "Extra Trees", "Random Forest", "LightGBM", "Logistic")
MIN_REVIEWED = 12


def inputs(run, directory):
    with connect(directory) as db:
        frame = db.execute("SELECT * FROM read_parquet(?) ORDER BY period, to_row", [str(run / "features.parquet")]).fetchdf()
    descriptions, calibration, _ = prepare_review(frame, HERE / "review_labels.csv")
    train = frame.loc[calibration.row_index].assign(label=calibration.label.to_numpy(), weight=calibration.sampling_weight.to_numpy())
    return frame, descriptions, train


def short_grid(run):
    trials = pd.read_csv(run / "trials.csv")
    ordered = trials.sort_values(["objective", "fold_std", "trial_id"], ascending=[False, True, True])
    grid = []
    for task in HEADS:
        for family in FAMILIES:
            all_family = ordered.loc[ordered.task.eq(task) & ordered.family.eq(family)]
            best = all_family.iloc[0]
            knob = all_family.loc[all_family.features.eq(best.features) & all_family.params.ne(best.params)].head(1)
            block = all_family.loc[all_family.features.ne(best.features)].head(1)
            grid.extend(pd.concat([all_family.head(1), knob, block]).to_dict(orient="records"))
    return grid


def fit(config, train):
    item = Candidate(config["family"], config["features"], loads(config["params"]))
    return fit_supervised(item, train, train.label.to_numpy(), train.weight.to_numpy(), config["task"])


def take(pool, scores, exclude=()):
    ordered = pool.assign(score=scores).sort_values(["score", "tie"], ascending=[False, True])
    return ordered.loc[~ordered.index.isin(exclude)].groupby("day", sort=False).head(PER_DAY).index


def select_cards(run, sessions, directory, memberships, strata, quota, design):
    parts = []
    salt = f"daily-precision-final/{design['stage']}"
    for group, selected in strata.groupby(strata, sort=True):
        weight = len(selected) / min(len(selected), quota)
        ids = sorted(selected.index, key=lambda row: sha256(f"{salt}/sample/{row}".encode()).hexdigest())[:quota]
        parts.append(memberships.loc[ids].assign(stratum=group, population=len(selected), weight=weight))
    picked = pd.concat(parts).reset_index()
    order = picked.to_row.map(lambda row: sha256(f"{salt}/blind/{row}".encode()).hexdigest())
    picked = picked.loc[order.sort_values().index].reset_index(drop=True)
    picked.insert(0, "review_id", np.arange(1, len(picked) + 1))
    with connect(directory) as db:
        cards = interview(db, run, sessions, picked)
    dump(directory / "blind_cards.json", cards)
    picked.to_csv(directory / "assignment.csv", index=False)
    dump(directory / "design.json", {**design, "cards": len(picked), "strata": strata.value_counts().to_dict()})
    print(f"Prepared {len(cards)} blind cards for {design['stage']}", flush=True)


def october(run, sessions, directory):
    verify_source(sessions)
    directory.mkdir(parents=True, exist_ok=True)
    frame, descriptions, train = inputs(run, directory)
    oct_frame = frame.loc[frame.period.eq("october") & ~frame.to_row.isin(descriptions.to_row)].set_index("to_row", drop=False)
    pool = pd.DataFrame({"day": oct_frame.to_start.dt.date, "tie": tie_key(oct_frame.to_row)}, index=oct_frame.index)
    blocks = {"early": (1, 11), "middle": (12, 21), "late": (22, 31)}
    grid = short_grid(run)
    hits = {}
    for config in grid:
        scores = pd.Series(np.nan, index=oct_frame.index)
        for low, high in blocks.values():
            held_out = oct_frame.to_start.dt.day.between(low, high)
            trained = train.loc[~train.to_start.dt.day.between(low, high)]
            scores.loc[held_out] = fit(config, trained).predict(oct_frame.loc[held_out])
        chosen = take(pool, scores)
        if len(chosen) != PER_DAY * pool.day.nunique() or not np.isfinite(scores).all():
            raise ValueError("Daily quotas or out-of-fold scores failed")
        hits[config["task"] + "_" + config["trial_id"]] = pool.index.isin(chosen)
    member = pd.DataFrame(hits, index=pool.index)
    route_votes = member.filter(regex="^route_").sum(axis=1)
    tech_votes = member.filter(regex="^technical_").sum(axis=1)
    union = route_votes.add(tech_votes).gt(0)
    rv, tv = route_votes.loc[union], tech_votes.loc[union]
    strata = pd.Series(np.select([(rv > 0) & (tv > 0), rv >= 4, tv >= 4, rv > 0],
                                ["both", "route_shared", "technical_shared", "route_diff"], default="technical_diff"), index=rv.index)
    select_cards(run, sessions, directory, member, strata, 38,
                 {"stage": "october", "run_id": run.name, "days": int(pool.day.nunique()),
                  "daily_quota_per_queue": PER_DAY, "blocks": blocks, "configurations": grid})


def reviewed(directory, path):
    table = pd.read_csv(directory / "assignment.csv", keep_default_na=False, float_precision="round_trip")
    labels = pd.read_csv(path, keep_default_na=False)
    data = table.merge(labels, on=["review_id", "to_row"], validate="one_to_one")
    if len(data) != len(labels) or len(data) != len(table) or not data.label.isin(list("BGSNU")).all():
        raise ValueError("The manual labels do not match the blind cards")
    return data


def select(oct_dir, labels, output):
    output.mkdir(parents=True, exist_ok=True)
    design = read(oct_dir / "design.json")
    data = reviewed(oct_dir, labels)
    grid = []
    for config in design["configurations"]:
        column = config["task"] + "_" + config["trial_id"]
        accepted = data.loc[data[column]]
        truth = confirmed(accepted.label.to_numpy(), TAGS[config["task"]])
        rate = float(np.average(truth, weights=accepted.weight)) if len(accepted) else None
        grid.append({**config, "precision_at_10": rate, "reviewed_alerts": len(accepted), "confirmed_reviewed": int(truth.sum()),
                     "effective_n": float(accepted.weight.sum() ** 2 / (accepted.weight ** 2).sum()) if len(accepted) else 0.0})
    scores = pd.DataFrame(grid)
    eligible = scores.loc[scores.reviewed_alerts.ge(MIN_REVIEWED)]
    details = ["task", "family", "features", "trial_id", "params", "precision_at_10",
               "reviewed_alerts", "confirmed_reviewed", "effective_n"]
    winners = {task: eligible.loc[eligible.task.eq(task), details].sort_values(
        ["precision_at_10", "effective_n", "trial_id"], ascending=[False, False, True]).iloc[0].to_dict() for task in HEADS}
    scores.to_csv(output / "october_precision_trials.csv", index=False)
    dump(output / "frozen_precision_selection.json", {"run_id": design["run_id"], "october_days": design["days"],
         "october_cards": design["cards"], "tested": len(scores), "min_reviewed_per_model": MIN_REVIEWED,
         "folds": design["blocks"], "labels_sha256": digest(labels), "winners": winners})


def november(run, sessions, selection, directory):
    verify_source(sessions)
    directory.mkdir(parents=True, exist_ok=True)
    frame, _, train = inputs(run, directory)
    frozen = read(selection / "frozen_precision_selection.json")
    if frozen["run_id"] != run.name:
        raise ValueError("Selection belongs to another version of the run")
    prev = ["previous_november_rows.csv", "fresh_review_labels.csv", "business_review_labels.csv"]
    excluded = set(pd.concat([pd.read_csv(HERE / p).to_row for p in prev]))
    nov_frame = frame.loc[frame.period.eq("november") & ~frame.to_row.isin(excluded)].set_index("to_row", drop=False)
    pool = pd.DataFrame({"day": nov_frame.to_start.dt.date, "tie": tie_key(nov_frame.to_row)}, index=nov_frame.index)
    base = joblib.load(run / "selected_models.joblib")
    challenger = {task: fit(frozen["winners"][task], train) for task in HEADS}
    joblib.dump(challenger, selection / "precision_challenger.joblib", compress=3)
    policies = {}
    for name, models in (("incumbent", base), ("precision_selected", challenger)):
        technical = take(pool, models["technical"].predict(nov_frame))
        route = take(pool, models["route"].predict(nov_frame), technical)
        if len(route) != PER_DAY * pool.day.nunique() or len(technical) != len(route):
            raise ValueError("A policy did not fill its daily slots")
        policies[name] = np.select([pool.index.isin(route), pool.index.isin(technical)], ["B", "T"], default="-")
    member = pd.DataFrame(policies, index=pool.index)
    strata = (member.incumbent + member.precision_selected).loc[lambda x: x.ne("--")]
    select_cards(run, sessions, directory, member, strata, 26,
                 {"stage": "november", "run_id": run.name, "days": int(pool.day.nunique()), "excluded": len(excluded),
                  "denominator": int(2 * PER_DAY * pool.day.nunique()), "daily_quota_per_queue": PER_DAY,
                  "freeze_sha256": digest(selection / "frozen_precision_selection.json")})


def evaluate(directory, labels_path, selection):
    protocol = read(directory / "design.json")
    if protocol["freeze_sha256"] != digest(selection / "frozen_precision_selection.json"):
        raise ValueError("The challenger changed after the test draw")
    data = reviewed(directory, labels_path)
    units = protocol["denominator"]
    truth = data.label.to_numpy()
    weights = data.weight.to_numpy()
    strata = list(data.groupby("stratum", sort=True).indices.values())
    checks = []
    estimates = []
    for column in ("incumbent", "precision_selected"):
        prediction = data[column].to_numpy()
        alarm = prediction != "-"
        hit = confirmed(truth, prediction)
        if not np.isclose(weights[alarm].sum(), units):
            raise ValueError("Stratified weights do not reproduce full alert count")
        weighted_hits = weights * hit
        score = 100 * weighted_hits.sum() / units
        backcheck = 100 * sum(data.population.iloc[pos[0]] * hit[pos].mean() for pos in strata) / units
        if not np.isclose(score, backcheck):
            raise ValueError("The two KPI calculations disagree")
        estimates.append(weighted_hits)
        checks.append({"policy": column, "confirmed_per_100": score, "reviewed": int(alarm.sum()),
                       "confirmed": int(hit.sum()), "unclear": int(np.sum(alarm & (truth == "U"))),
                       **{f"{task}_confirmed_per_100": 200 * weighted_hits[prediction == TAGS[task]].sum() / units for task in HEADS}})
    pair = estimates[1] - estimates[0]
    rng = np.random.default_rng(SEED)
    boot = [sum(pair[rng.choice(pos, len(pos), replace=True)].sum() for pos in strata) * 100 / units for _ in range(3000)]
    low, high = np.quantile(boot, (.025, .975))
    outcome = {"protocol": protocol, "labels_sha256": digest(labels_path), "checks": checks,
               "module_sha256": digest(Path(__file__)), "reviewers": 1,
               "delta": 100 * pair.sum() / units, "delta_low": low, "delta_high": high,
               "adopt_challenger": bool(low > 0), "labels": data.label.value_counts().to_dict()}
    dump(selection / "final_precision_report.json", outcome)
    print(selection / "final_precision_report.json", flush=True)


def replay(run, sessions, output):
    with TemporaryDirectory(prefix="mobility-final-") as temp:
        temp = Path(temp)
        october(run, sessions, temp / "october")
        select(temp / "october", HERE / "precision_october_labels.csv", output)
        november(run, sessions, output, temp / "november")
        evaluate(temp / "november", HERE / "precision_november_labels.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("october", "select", "november", "evaluate", "replay"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage != "replay" and args.work is None:
        parser.error("--work is required for separate stages")
    match args.stage:
        case "october": october(args.run, args.sessions, args.work / "october")
        case "select": select(args.work / "october", HERE / "precision_october_labels.csv", args.output)
        case "november": november(args.run, args.sessions, args.output, args.work / "november")
        case "evaluate": evaluate(args.work / "november", HERE / "precision_november_labels.csv", args.output)
        case "replay": replay(args.run, args.sessions, args.output)
