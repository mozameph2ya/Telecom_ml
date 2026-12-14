"""Freeze a daily review budget, then evaluate it on a disjoint blind sample."""

import argparse
from hashlib import sha256
from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from mobility_benchmark import SEED, Candidate, fit_supervised, tie_key
from mobility_data import connect, verify_source
from mobility_pipeline import digest, prepare_review
from mobility_review import context, dump, read

HERE = Path(__file__).resolve().parent
PER_DAY = 10
NEAR_PER_DAY = 50
DRAW = {"queue": 23, "near": 25, "quiet": 90}
SALT = "mobility-daily-queue-blind-v1"
POLICIES = {
    "CatBoost + Extra Trees": ("cat", "extra"),
    "XGBoost + Extra Trees": ("xgb", "extra"),
    "CatBoost + Random Forest": ("cat", "rf"),
    "XGBoost + Random Forest": ("xgb", "rf"),
}


def model_scores(run, features, november):
    _, oct_labels, _ = prepare_review(features, HERE / "review_labels.csv")
    dev = features.loc[oct_labels.row_index]
    labels, weights = oct_labels.label.to_numpy(), oct_labels.sampling_weight.to_numpy()
    manifest = read(run / "manifest.json")
    previous = joblib.load(run / "selected_models.joblib")
    models = pd.read_csv(run / "models.csv")
    trials = pd.read_csv(run / "trials.csv").set_index(["task", "trial_id"])
    policy_models = {"cat": previous["route"], "extra": previous["technical"]}
    frozen = {"cat": manifest["winners"]["route"]["trial_id"],
              "extra": manifest["winners"]["technical"]["trial_id"]}
    for nick, task, family in (("xgb", "route", "XGBoost"), ("rf", "technical", "Random Forest")):
        selected = models.loc[models.task.eq(task) & models.family.eq(family)].iloc[0]
        trial = trials.loc[task, selected.trial_id]
        params = loads(trial.params)
        policy_models[nick] = fit_supervised(Candidate(family, trial.features, params), dev, labels, weights, task)
        frozen[nick] = selected.trial_id
    return pd.DataFrame({key: model.predict(november) for key, model in policy_models.items()}, index=november.index), frozen


def queues(pool):
    order = {key: pool.sort_values([key, "tie"], ascending=[False, True]) for key in ("cat", "xgb", "extra", "rf")}
    memberships, routes, techniques = {}, {}, {}
    for name, (router, technician) in POLICIES.items():
        tech = order[technician].groupby("day", sort=False).head(PER_DAY).index
        route = order[router].loc[~order[router].index.isin(tech)].groupby("day", sort=False).head(PER_DAY).index
        days = pool.day.nunique()
        if len(tech) != PER_DAY * days or len(route) != PER_DAY * days or route.intersection(tech).size:
            raise ValueError("The daily slot budget or deduplication failed")
        memberships[name] = np.select([pool.index.isin(route), pool.index.isin(tech)], ["B", "T"], default="-")
        routes[name], techniques[name] = len(route), len(tech)
    mask = pd.DataFrame(memberships, index=pool.index)
    near = set().union(*(order[key].groupby("day", sort=False).head(NEAR_PER_DAY).index for key in order))
    group = mask.agg("".join, axis=1)
    empty = group.str.fullmatch("-+")
    group = group.mask(empty, pd.Series(np.where(pool.index.isin(near), "near", "quiet"), index=pool.index))
    return mask, group, {name: {"route": routes[name], "technical": techniques[name]} for name in POLICIES}


def interview(db, run, sessions, selection):
    cards = context(db, run, sessions, selection)
    dest_stats = db.sql('''
        SELECT s.to_row, count(h.to_row) AS previous_arrivals
        FROM selected s LEFT JOIN history h ON s.user_id = h.user_id AND s.to_latitude = h.to_latitude
          AND s.to_longitude = h.to_longitude GROUP BY s.to_row
    ''').fetchdf().set_index("to_row").previous_arrivals
    for idx, row in enumerate(selection.to_row):
        cards[idx]["previous_arrivals"] = int(dest_stats.loc[row])
    return cards


def draw(run, sessions, directory):
    verify_source(sessions)
    directory.mkdir(parents=True, exist_ok=True)
    excluded = set(pd.read_csv(HERE / "previous_november_rows.csv").to_row) | set(pd.read_csv(HERE / "fresh_review_labels.csv").to_row)
    with connect(directory) as db:
        all_features = db.execute("SELECT * FROM read_parquet(?) ORDER BY period, to_row", [str(run / "features.parquet")]).fetchdf()
        unseen = all_features.loc[all_features.period.eq("november") & ~all_features.to_row.isin(excluded)].copy()
        scores, frozen = model_scores(run, all_features, unseen)
        pool = scores.assign(day=unseen.to_start.dt.date, tie=tie_key(unseen.to_row), to_row=unseen.to_row).set_index("to_row")
        masks, groups, totals = queues(pool)
        groups = groups.rename("stratum")
        selected = []
        counts = groups.value_counts().sort_index().to_dict()
        for group, part in groups.groupby(groups, sort=True):
            mode = group if group in ("near", "quiet") else "queue"
            size = min(DRAW[mode], len(part))
            ids = sorted(part.index, key=lambda row: sha256(f"{SALT}/pick/{row}".encode()).hexdigest())[:size]
            selected.append(masks.loc[ids].assign(stratum=group, population=len(part), weight=len(part) / size))
        selection = pd.concat(selected).reset_index()
        order = selection.to_row.map(lambda row: sha256(f"{SALT}/order/{row}".encode()).hexdigest())
        selection = selection.loc[order.sort_values().index].reset_index(drop=True)
        selection.insert(0, "review_id", np.arange(1, len(selection) + 1))
        cards = interview(db, run, sessions, selection)
    method = {"run_id": run.name, "module_sha256": digest(Path(__file__)), "trials": frozen, "salt": SALT,
              "daily_quota_per_queue": PER_DAY, "excluded_prior": len(excluded), "unseen_population": len(pool),
              "days": int(pool.day.nunique()), "slots": totals, "strata": counts,
              "sample_counts": selection.stratum.value_counts().sort_index().to_dict(), "sample_total": len(cards)}
    dump(directory / "design.json", method)
    dump(directory / "blind_cards.json", cards)
    selection.to_csv(directory / "assignment.csv", index=False)
    print(f"Prepared {len(cards)} blind cards", flush=True)


def confirmed(labels, column):
    return ((column == "B") & (labels == "B")) | ((column == "T") & np.isin(labels, ("G", "S")))


def score(directory, labels_file, output):
    design = read(directory / "design.json")
    sample = pd.read_csv(directory / "assignment.csv", float_precision="round_trip")
    notes = pd.read_csv(labels_file, keep_default_na=False)
    optional_ids = ["review_id", "to_row"] if "to_row" in notes else ["review_id"]
    joined = sample.merge(notes, on=optional_ids, validate="one_to_one")
    if len(joined) != len(sample) or len(notes) != len(sample) or not joined.label.isin(list("BGSNU")).all():
        raise ValueError("The blinded cards and reviewed labels differ")
    if not joined.loc[joined.label.eq("S"), "confirmation"].isin(("visible", "later")).all():
        raise ValueError("Every switching anomaly requires timing of confirmation")
    if not joined.loc[joined.label.ne("S"), "confirmation"].eq("").all():
        raise ValueError("Switch timing only applies to S")
    output.mkdir(parents=True, exist_ok=True)
    labels = joined.label.to_numpy()
    weight = joined.weight.to_numpy()
    groups = joined.groupby("stratum", sort=True).indices
    rng = np.random.default_rng(SEED)
    bootstrap = [np.concatenate([rng.choice(pos, size=len(pos), replace=True) for pos in groups.values()])
                 for _ in range(2000)]
    draws = np.stack(bootstrap)
    performances, points = {}, []
    for name in POLICIES:
        assignment = joined[name].to_numpy()
        hit = confirmed(labels, assignment)
        sent = assignment != "-"
        denom = sum(design["slots"][name].values())
        if not np.isclose(weight[sent].sum(), denom):
            raise ValueError("Stratified weights do not reproduce the full queue")
        raw_confirmed = int(hit.sum())
        rate = weight[hit].sum() / denom
        design_rate = sum(joined.population.iloc[pos[0]] * hit[pos].mean() for pos in groups.values()) / denom
        if not np.isclose(rate, design_rate):
            raise ValueError("Row weights and stratum-level estimates disagree")
        values = weight * hit
        performances[name] = values[draws].sum(axis=1) / denom
        lo, hi = np.quantile(performances[name], (.025, .975))
        points.append({"policy": name, "confirmed_per_100": 100 * rate, "low": 100 * lo, "high": 100 * hi,
                       "slots": denom, "reviewed_alerts": int(sent.sum()), "confirmed_cards": raw_confirmed,
                       "unclear_cards": int(np.sum((labels == "U") & sent)),
                       "route_confirmed_per_100": 100 * weight[hit & (assignment == "B")].sum() / design["slots"][name]["route"],
                       "technical_confirmed_per_100": 100 * weight[hit & (assignment == "T")].sum() / design["slots"][name]["technical"]})
    base = next(iter(POLICIES))
    for row in points:
        delta = performances[row["policy"]] - performances[base]
        row["delta_vs_frozen"] = round(row["confirmed_per_100"] - points[0]["confirmed_per_100"], 10)
        row["delta_low"], row["delta_high"] = np.round(100 * np.quantile(delta, (.025, .975)), 10)
    checks = {"queue": joined.loc[~joined.stratum.isin(["near", "quiet"])],
              "near": joined.loc[joined.stratum.eq("near")], "quiet": joined.loc[joined.stratum.eq("quiet")]}
    counts = {key: table.label.value_counts().sort_index().to_dict() for key, table in checks.items()}
    timing = {key: table.loc[table.label.eq("S"), "confirmation"].value_counts().to_dict() for key, table in checks.items()}
    pd.DataFrame(points).to_csv(output / "primary_kpi.csv", index=False)
    dump(output / "business_review.json", {"design": design, "labels_sha256": digest(labels_file),
         "reviewer_count": 1, "counts": counts, "switch_confirmation": timing, "policies": points})


def peer_packet(directory, destination):
    """Prepare a second-reader packet without the assignment or first decisions."""
    source = pd.read_csv(directory / "assignment.csv")
    cards = {card["review_id"]: card for card in read(directory / "blind_cards.json")}
    picks = []
    for group, table in source.groupby("stratum", sort=True):
        amount = {"quiet": 8, "near": 5}.get(group, 4)
        order = table.review_id.map(lambda key: sha256(f"{SALT}/peer/{key}".encode()).hexdigest())
        picks.extend(table.loc[order.sort_values().head(amount).index, "review_id"])
    picks.sort(key=lambda key: sha256(f"{SALT}/peer-order/{key}".encode()).hexdigest())
    destination.mkdir(parents=True, exist_ok=True)
    packet = [{**cards[key], "review_id": index} for index, key in enumerate(picks, 1)]
    dump(destination / "cards.json", packet)
    template = destination / "decisions.csv"
    if not template.is_file():
        pd.DataFrame({"review_id": range(1, len(packet) + 1), "label": "", "confirmation": "", "reason": ""}).to_csv(
            template, index=False)
    pd.DataFrame({"peer_id": range(1, len(packet) + 1), "original_review_id": picks}).to_csv(
        destination.parent / "peer_mapping.csv", index=False)
    (destination / "README.md").write_text("""# Повторная слепая разметка

В `cards.json` только контекст переходов. Заполните `decisions.csv`.

- `B` — необычный для абонента, физически правдоподобный маршрут. Смотрите на личную историю, повторяемость места и время пребывания.
- `G` — явное несоответствие расстояния и времени.
- `S` — подтверждённое быстрое переключение между близкими вышками.
- `N` — обычное событие.
- `U` — недостаточно информации для решения.

Для `S` укажите `visible`, если последовательность уже видна к моменту перехода, или `later`, если её подтверждают следующие сессии. Для остальных меток оставьте поле пустым. В `reason` кратко объясните решение.

Буквы `A` и `B` обозначают исходную и целевую вышку, `a` и `b` — соседние, `x` — другие, `?` — отсутствующие координаты. Временная шкала содержит смещение относительно перехода и длительность сессии в секундах.
""", encoding="utf-8")


def onset(run, output):
    """Contrast the first leg and a confirming return in retrospective sequences."""
    transitions = str(run / "transitions.parquet")
    predictions = str(run / "predictions_november.parquet")
    with connect(output) as db:
        summary = db.execute('''
            WITH month AS (
                SELECT t.*, p.technical_flag, f.log_previous_move_age
                FROM read_parquet(?) t JOIN read_parquet(?) p USING(to_row)
                JOIN read_parquet(?) f USING(to_row)
                WHERE NOT p.abstained
            ), isolated AS (
                SELECT a.technical_flag AS first_alert, b.technical_flag AS return_alert,
                       epoch(b.to_start - a.to_start) AS delay
                FROM month a JOIN month b ON a.to_row = b.from_row
                WHERE a.from_latitude = b.to_latitude AND a.from_longitude = b.to_longitude
                  AND greatest(a.distance_km, b.distance_km) <= 2.5
                  AND epoch(b.to_start - a.to_start) BETWEEN 1 AND 300
                  AND a.log_previous_move_age >= ln(301)
            )
            SELECT count(*) AS sequences, count(*) FILTER (WHERE first_alert) AS first_alert,
                   count(*) FILTER (WHERE return_alert) AS return_alert,
                   count(*) FILTER (WHERE return_alert AND NOT first_alert) AS found_on_return_only,
                   count(*) FILTER (WHERE first_alert OR return_alert) AS any_alert,
                   median(delay) FILTER (WHERE return_alert AND NOT first_alert) AS return_delay_seconds
            FROM isolated
        ''', [transitions, predictions, str(run / "features.parquet")]).fetchdf()
    summary.to_csv(output / "onset_diagnostic.csv", index=False)


def run_business_review(run, sessions, output):
    with TemporaryDirectory(prefix="mobility-business-blind-") as folder:
        scratch = Path(folder)
        draw(run, sessions, scratch)
        score(scratch, HERE / "business_review_labels.csv", output)
        peer_packet(scratch, output / "peer_review")
    onset(run, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    sampler, grader = commands.add_parser("draw"), commands.add_parser("score")
    replay = commands.add_parser("replay")
    sampler.add_argument("--run", required=True, type=Path)
    sampler.add_argument("--sessions", required=True, type=Path)
    sampler.add_argument("--directory", required=True, type=Path)
    grader.add_argument("--directory", required=True, type=Path)
    grader.add_argument("--labels", required=True, type=Path)
    grader.add_argument("--output", required=True, type=Path)
    replay.add_argument("--run", required=True, type=Path)
    replay.add_argument("--sessions", required=True, type=Path)
    replay.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.action == "draw":
        draw(args.run.resolve(), args.sessions.resolve(), args.directory.resolve())
    elif args.action == "score":
        score(args.directory.resolve(), args.labels.resolve(), args.output.resolve())
    else:
        run_business_review(args.run.resolve(), args.sessions.resolve(), args.output.resolve())
