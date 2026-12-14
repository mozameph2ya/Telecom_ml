"""Grouped model selection, feature ablations, and a two-head scoring policy."""

from dataclasses import dataclass
import hashlib
import json

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from mobility_features import FEATURE_SETS

SEED = 42
BUDGET = 0.01
STUDY_VERSION = "2.0.0"
TASKS = {"route": frozenset("B"), "technical": frozenset("GS"), "switch": frozenset("S")}

PARAMETERS = {
    "Logistic": ({"C": 0.35}, {"C": 0.04}, {"C": 1.5}, {"C": 0.12, "penalty": "l1"}),
    "SVM (RBF)": ({"C": 0.8}, {"C": 0.2}, {"C": 2.5}, {"C": 1.0, "gamma": 0.03}),
    "Random Forest": ({"max_depth": 5, "min_samples_leaf": 4}, {"max_depth": 3, "min_samples_leaf": 6},
                      {"max_depth": 8, "min_samples_leaf": 2}, {"max_depth": 6, "min_samples_leaf": 3, "max_features": 0.7}),
    "Extra Trees": ({"max_depth": 5, "min_samples_leaf": 4}, {"max_depth": 3, "min_samples_leaf": 6},
                    {"max_depth": 8, "min_samples_leaf": 2}, {"max_depth": 6, "min_samples_leaf": 3, "max_features": 0.7}),
    "HistGradientBoosting": ({"max_leaf_nodes": 7, "min_samples_leaf": 10}, {"max_leaf_nodes": 4, "min_samples_leaf": 15},
                             {"max_leaf_nodes": 10, "min_samples_leaf": 6}, {"max_leaf_nodes": 6, "min_samples_leaf": 8, "l2_regularization": 6.0}),
    "CatBoost": ({"depth": 4, "l2_leaf_reg": 5}, {"depth": 3, "l2_leaf_reg": 8},
                 {"depth": 5, "l2_leaf_reg": 3}, {"depth": 4, "l2_leaf_reg": 10, "iterations": 140}),
    "LightGBM": ({"num_leaves": 7, "min_child_samples": 8}, {"num_leaves": 4, "min_child_samples": 14},
                 {"num_leaves": 12, "min_child_samples": 5}, {"num_leaves": 7, "min_child_samples": 6, "reg_lambda": 6.0}),
    "XGBoost": ({"max_depth": 3, "min_child_weight": 2}, {"max_depth": 2, "min_child_weight": 4},
                {"max_depth": 5, "min_child_weight": 1}, {"max_depth": 3, "min_child_weight": 1, "reg_lambda": 6.0}),
}

BASELINES = {"Общие частоты": "global_score", "Марковская личная": "personal_score",
             "Марковская относительная": "relative_score", "Геометрическое правило": "rule_score",
             "Робастный профиль": None, "Правило переключений": None}

UNSUPERVISED = {"Isolation Forest": [("G", {"max_samples": 256}), ("G+S", {"max_samples": 512}),
                                     ("G+H", {"max_samples": 512}), ("G+S+H+C", {"max_samples": 512})],
                "LOF": [("G", {"n_neighbors": 20}), ("G", {"n_neighbors": 45}),
                        ("G+S", {"n_neighbors": 20}), ("H", {"n_neighbors": 30})]}


def estimator_for(family, params):
    if family == "Logistic":
        return LogisticRegression(solver="liblinear", max_iter=1200, random_state=SEED, **params)
    if family == "SVM (RBF)":
        return SVC(kernel="rbf", cache_size=200, random_state=SEED, **params)
    if family in ("Random Forest", "Extra Trees"):
        cls = RandomForestClassifier if family == "Random Forest" else ExtraTreesClassifier
        return cls(n_estimators=64, n_jobs=1, random_state=SEED, **params)
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(**{"max_iter": 65, "learning_rate": 0.10, "early_stopping": False,
                                                "l2_regularization": 2.0, "random_state": SEED, **params})
    if family == "CatBoost":
        return CatBoostClassifier(**{"iterations": 80, "learning_rate": 0.08, "verbose": False,
                                     "allow_writing_files": False, "thread_count": 1, "random_seed": SEED, **params})
    if family == "LightGBM":
        return LGBMClassifier(**{"n_estimators": 70, "learning_rate": 0.08, "reg_lambda": 2.0, "verbosity": -1,
                                 "deterministic": True, "force_col_wise": True, "n_jobs": 1, "random_state": SEED, **params})
    if family == "XGBoost":
        return XGBClassifier(**{"n_estimators": 70, "learning_rate": 0.08, "reg_lambda": 2.0, "tree_method": "hist",
                                "n_jobs": 1, "random_state": SEED, **params})
    raise ValueError(family)


def targets(labels, task):
    return np.isin(labels, list(TASKS[task])).astype(np.int8)


def ap(y, scores, weights):
    if not (weights[y == 1].sum() and weights[y == 0].sum()):
        return np.nan
    return float(average_precision_score(y, scores, sample_weight=weights))


def quality(labels, scores, weights, task):
    main = ap(targets(labels, task), scores, weights)
    if task != "technical":
        return {"objective": main, "ap": main, "ap_geometry": np.nan, "ap_switch": np.nan}
    g, s = labels != "S", labels != "G"
    geom = ap((labels[g] == "G").astype(np.int8), scores[g], weights[g])
    switch = ap((labels[s] == "S").astype(np.int8), scores[s], weights[s])
    return {"objective": float((geom + switch) / 2), "ap": main, "ap_geometry": geom, "ap_switch": switch}


def binary_metrics(y, flagged, weights):
    positives = y.astype(bool)
    hit = weights[positives & flagged].sum()
    alarms, expected = weights[flagged].sum(), weights[positives].sum()
    return {"precision": hit / alarms if alarms else np.nan, "recall": hit / expected if expected else np.nan,
            "f1": 2 * hit / (alarms + expected) if alarms + expected else np.nan,
            "reviewed_alerts": int(flagged.sum()), "reviewed_positives": int(positives.sum()),
            "reviewed_hits": int((positives & flagged).sum())}


def tie_key(ids):
    key = np.asarray(ids, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    key = (key ^ (key >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    key = (key ^ (key >> 27)) * np.uint64(0x94D049BB133111EB)
    return key ^ (key >> 31)


def cutoff(scores, ids, fraction=BUDGET):
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("The budget needs a nonempty finite score distribution")
    keys = tie_key(ids)
    order = np.lexsort((keys, -scores))
    border = order[int(np.ceil(len(scores) * fraction)) - 1]
    return float(scores[border]), int(keys[border])


def apply_cutoff(scores, ids, border):
    return (scores > border[0]) | ((scores == border[0]) & (tie_key(ids) <= np.uint64(border[1])))


def percentiles(reference, scores):
    sorted_reference = np.sort(reference)
    lo = np.searchsorted(sorted_reference, scores, side="left")
    hi = np.searchsorted(sorted_reference, scores, side="right")
    return (lo + hi + 1) / (2 * (len(sorted_reference) + 1))


@dataclass
class Fitted:
    family: str
    cols: tuple
    model: object = None

    def predict(self, frame):
        if self.family == "Правило переключений":
            return (frame["rapid_return"] + 0.60 * frame["return_5m"] + 0.25 * frame["return_15m"]
                    + 0.20 * frame["bounce_15m"] + 0.015 * np.minimum(frame["switches_2m"], 12)).to_numpy()
        if self.family == "Робастный профиль":
            return np.maximum(frame["distance_deviation"], frame["elapsed_deviation"]).to_numpy()
        if self.family in BASELINES:
            return frame[BASELINES[self.family]].to_numpy()
        X = frame.loc[:, list(self.cols)].to_numpy()
        if self.family in UNSUPERVISED:
            return -self.model.score_samples(X)
        if self.family == "LightGBM":
            return self.model.booster_.predict(X, num_threads=1)
        if self.family == "SVM (RBF)":
            return self.model.decision_function(X)
        return self.model.predict_proba(X)[:, 1]


@dataclass
class Fused:
    primary: Fitted
    switching: Fitted
    reference_primary: np.ndarray
    reference_switch: np.ndarray
    penalty: float

    def predict(self, frame):
        p = percentiles(self.reference_primary, self.primary.predict(frame))
        s = percentiles(self.reference_switch, self.switching.predict(frame))
        return np.maximum(p, s - self.penalty)


@dataclass(frozen=True)
class Candidate:
    family: str
    block: str
    params: dict

    @property
    def id(self):
        key = json.dumps([self.family, self.block, self.params], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()[:12]


def static_models(features):
    fit_rows = features.loc[features["period"].eq("fit")]
    fitted = [(Candidate(name, "—", {}), Fitted(name, ())) for name in BASELINES]
    for family, choices in UNSUPERVISED.items():
        for block, params in choices:
            cols = FEATURE_SETS[block]
            size = 15000 if family == "Isolation Forest" else 6000
            X = fit_rows.sample(n=min(size, len(fit_rows)), random_state=SEED).loc[:, list(cols)].to_numpy()
            if family == "Isolation Forest":
                model = IsolationForest(n_estimators=75, n_jobs=1, random_state=SEED, **params).fit(X)
            else:
                model = make_pipeline(RobustScaler(), LocalOutlierFactor(novelty=True, n_jobs=1, **params)).fit(X)
            fitted.append((Candidate(family, block, params), Fitted(family, cols, model)))
    return fitted


def fit_supervised(candidate, train, labels, weights, task):
    y = targets(labels, task)
    if len(np.unique(y)) != 2:
        raise ValueError(f"Task {task} requires both classes in each fold")
    model = estimator_for(candidate.family, candidate.params)
    sample_weights = weights / np.bincount(y, weights=weights)[y] * (len(y) / 2)
    cols = FEATURE_SETS[candidate.block]
    matrix = train.loc[:, list(cols)].to_numpy()
    if candidate.family in ("Logistic", "SVM (RBF)"):
        model = make_pipeline(StandardScaler(), model)
        model.fit(matrix, y, **{model.steps[-1][0] + "__sample_weight": sample_weights})
    else:
        model.fit(matrix, y, sample_weight=sample_weights)
    return Fitted(candidate.family, cols, model)


def cv_parts(october, labels):
    groups = october["user_id"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    parts = list(splitter.split(october, labels, groups))
    for train, valid in parts:
        if np.intersect1d(groups[train], groups[valid]).size:
            raise ValueError("A user appeared in both sides of an October fold")
    return parts


def crossfit(candidate, task, observed, labels, weights, parts, reference=None):
    oof = np.full(len(labels), np.nan)
    for train, valid in parts:
        model = fit_supervised(candidate, observed.iloc[train], labels[train], weights[train], task)
        score = model.predict(observed.iloc[valid])
        oof[valid] = percentiles(model.predict(reference), score) if reference is not None else score
    if not np.isfinite(oof).all():
        raise ValueError(f"Nonfinite October OOF scores in {candidate.family}")
    return oof


def registered_row(task, candidate, phase, score, labels, weights, parts):
    row = {"task": task, "family": candidate.family, "features": candidate.block, "trial_id": candidate.id,
           "params": json.dumps(candidate.params, sort_keys=True), "phase": phase}
    row.update(quality(labels, score, weights, task))
    folds = [quality(labels[valid], score[valid], weights[valid], task)["objective"] for _, valid in parts]
    row["fold_std"] = float(np.nanstd(folds))
    row["valid_folds"] = int(np.isfinite(folds).sum())
    return row


def run_search(features, calibrated):
    calibration = features.loc[calibrated["row_index"]]
    labels, weights = calibrated["label"].to_numpy(), calibrated["sampling_weight"].to_numpy()
    parts = cv_parts(calibration, labels)
    static = [(c, fitted, fitted.predict(calibration)) for c, fitted in static_models(features)]
    records, shortlist = [], {}
    for task in TASKS:
        candidates = {}
        for candidate, model, oof in static:
            row = registered_row(task, candidate, "reference", oof, labels, weights, parts)
            records.append(row)
            candidates.setdefault(candidate.family, []).append((row, candidate, model))
        for family, grid in PARAMETERS.items():
            tried = []
            for block in FEATURE_SETS:
                candidate = Candidate(family, block, grid[0])
                row = registered_row(task, candidate, "features", crossfit(candidate, task, calibration, labels, weights, parts),
                                     labels, weights, parts)
                records.append(row)
                tried.append((row, candidate, None))
            best_blocks = [entry[1].block for entry in sorted(tried, key=lambda e: e[0]["objective"], reverse=True)[:2]]
            for block in best_blocks:
                for params in grid[1:]:
                    candidate = Candidate(family, block, params)
                    row = registered_row(task, candidate, "parameters", crossfit(candidate, task, calibration, labels, weights, parts),
                                         labels, weights, parts)
                    records.append(row)
                    tried.append((row, candidate, None))
            candidates[family] = tried
        shortlist[task] = {family: max(entries, key=lambda e: (e[0]["objective"], -e[0]["fold_std"]))
                           for family, entries in candidates.items()}
        print(f"{task}: {sum(r['task'] == task for r in records)} trials", flush=True)

    # Calibrate both internal technical heads to the same October score scale before combining them.
    direct = max((shortlist["technical"][family] for family in PARAMETERS), key=lambda e: e[0]["objective"])[1]
    sequence = max((shortlist["switch"][family] for family in PARAMETERS), key=lambda e: e[0]["objective"])[1]
    oct_frame = features.loc[features["period"].eq("october")]
    ref = oct_frame.sample(n=2500, random_state=SEED)
    direct_oof = crossfit(direct, "technical", calibration, labels, weights, parts, reference=ref)
    sequence_oof = crossfit(sequence, "switch", calibration, labels, weights, parts, reference=ref)
    direct_model = fit_supervised(direct, calibration, labels, weights, "technical")
    sequence_model = fit_supervised(sequence, calibration, labels, weights, "switch")
    ref_direct = direct_model.predict(ref)
    ref_switch = sequence_model.predict(ref)
    hybrids = []
    for penalty in (0.0, 0.01, 0.03, 0.08, 0.15, 0.30):
        candidate = Candidate("Два технических канала", "rank fusion", {"penalty": penalty, "technical_trial": direct.id, "switch_trial": sequence.id})
        oof = np.maximum(direct_oof, sequence_oof - penalty)
        row = registered_row("technical", candidate, "fusion", oof, labels, weights, parts)
        records.append(row)
        hybrids.append((row, candidate, Fused(direct_model, sequence_model, ref_direct, ref_switch, penalty)))
    shortlist["technical"]["Два технических канала"] = max(hybrids, key=lambda entry: entry[0]["objective"])
    return pd.DataFrame(records), shortlist


def index_reviews(features, reviews):
    indexed = reviews.merge(features[["to_row", "period"]].reset_index(names="row_index"),
                             on="to_row", validate="one_to_one", how="left")
    if (indexed["row_index"].isna().any() or not indexed["period"].equals(indexed["review_month"])
            or not indexed["label"].isin(list("BGSNU")).all() or not (indexed["sampling_weight"] > 0).all()):
        raise ValueError("Review rows or dates differ from the prepared transitions")
    return indexed


def evaluate_frame(selected, reviewed, task, threshold):
    valid = reviewed["label"].ne("U")
    tests = reviewed.loc[valid]
    labels = tests["label"].to_numpy()
    weights = tests["sampling_weight"].to_numpy()
    scores = selected.loc[tests["row_index"], "score"].to_numpy()
    pred = apply_cutoff(scores, tests["to_row"].to_numpy(), threshold)
    metrics = quality(labels, scores, weights, task)
    metrics["roc_auc"] = roc_auc_score(targets(labels, task), scores, sample_weight=weights)
    for key, value in binary_metrics(targets(labels, task), pred, weights).items():
        metrics[key] = value
    for label in ("B", "G", "S"):
        detected = labels == label
        metrics[f"hits_{label}"] = int((detected & pred).sum())
        metrics[f"reviewed_{label}"] = int(detected.sum())
    return metrics
