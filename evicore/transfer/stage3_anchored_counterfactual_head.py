from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from evicore.transfer.three_classifier_heads import (
    EPS,
    evaluate,
    logit,
    read_jsonl,
    sigmoid,
    trajectory_features,
)

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover - the full experiment requires LightGBM
    raise RuntimeError("LightGBM is required for the SACDH experiment") from exc


STATIC_FEATURES = np.r_[
    np.arange(0, 31),
    np.arange(65, 84),
    np.arange(93, 129),
    np.arange(174, 177),
]
TRAJECTORY_CONTEXT_FEATURES = np.r_[
    np.arange(31, 65),
    np.arange(129, 174),
]


def point_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log1p(-p))


def rank_percentile(score: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(score), kind="stable")
    rank = np.empty(len(order), dtype=np.float64)
    rank[order] = np.arange(len(order), dtype=np.float64)
    return rank / max(1, len(order) - 1)


def load_stage3_artifacts(
    feature_path: Path,
    score_path: Path,
    feature_key: str = "features",
    score_key: str = "stage3_probability",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.load(feature_path)
    scores = np.load(score_path)
    if feature_key not in features:
        raise KeyError(f"{feature_path} does not contain feature key {feature_key}")
    if score_key not in scores:
        raise KeyError(f"{score_path} does not contain score key {score_key}")
    feature_values = np.asarray(features[feature_key], dtype=np.float32)
    score_values = np.asarray(scores[score_key], dtype=np.float64).reshape(-1)
    feature_nodes = (
        features["node_ids"].astype(np.int64)
        if "node_ids" in features
        else np.arange(len(feature_values), dtype=np.int64)
    )
    score_nodes = (
        scores["node_ids"].astype(np.int64)
        if "node_ids" in scores
        else np.arange(len(score_values), dtype=np.int64)
    )
    if not np.array_equal(feature_nodes, score_nodes):
        raise ValueError("Stage3 feature and score node ids are not aligned")
    return (
        feature_nodes,
        feature_values,
        score_values,
    )


def aligned_positions(sorted_nodes: np.ndarray, requested: np.ndarray) -> np.ndarray:
    position = np.searchsorted(sorted_nodes, requested)
    if np.any(position >= len(sorted_nodes)) or not np.array_equal(
        sorted_nodes[position], requested
    ):
        raise ValueError("Requested nodes are missing from Stage3 artifacts")
    return position


def load_split(
    csv_path: Path,
    trajectory_path: Path,
    core_path: Path,
    stage3_nodes: np.ndarray,
    stage3_features: np.ndarray,
    stage3_probability: np.ndarray,
    prior_boundary: float,
) -> dict[str, np.ndarray]:
    frame = pd.read_csv(csv_path)
    node = frame["node_id"].to_numpy(np.int64)
    position = aligned_positions(stage3_nodes, node)
    base_probability = stage3_probability[position]
    prior_probability = frame["prior"].to_numpy(np.float64)
    transport_probability = frame["consensus_transport_fixed"].to_numpy(np.float64)
    delta = logit(transport_probability) - logit(prior_probability)
    queried = np.abs(delta) > 1e-10
    trajectories = read_jsonl(trajectory_path)
    cores = read_jsonl(core_path)
    nav = np.zeros((len(frame), 14), dtype=np.float32)
    queried_rows = np.flatnonzero(queried)
    for row in queried_rows:
        query = int(node[row])
        nav[row] = trajectory_features(trajectories.get(query), cores.get(query))
    base_logit = logit(base_probability)
    derived = np.column_stack(
        [
            base_logit,
            base_logit - prior_boundary,
            np.abs(base_logit - prior_boundary),
            logit(prior_probability),
            delta,
            np.abs(delta),
            np.sign(delta),
            rank_percentile(base_probability),
            queried.astype(np.float64),
        ]
    ).astype(np.float32)
    return {
        "node": node,
        "y": frame["label"].to_numpy(np.int64),
        "base_probability": base_probability,
        "base_logit": base_logit,
        "prior_probability": prior_probability,
        "transport_probability": transport_probability,
        "delta": delta,
        "queried": queried,
        "stage3_features": stage3_features[position],
        "nav_features": nav,
        "derived_features": derived,
    }


def branch_matrices(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    stage3 = data["stage3_features"]
    nav = data["nav_features"]
    derived = data["derived_features"]
    if stage3.shape[1] <= int(max(STATIC_FEATURES.max(), TRAJECTORY_CONTEXT_FEATURES.max())):
        # Cross-dataset backbones do not share DGraphFin Stage3 feature semantics.
        # Keep the three evidential views, but avoid dataset-specific column indices.
        return {
            "static": np.column_stack([stage3, derived]),
            "trajectory": np.column_stack([nav, derived]),
            "joint": np.column_stack([stage3, nav, derived]),
        }
    return {
        "static": np.column_stack([stage3[:, STATIC_FEATURES], derived]),
        "trajectory": np.column_stack([stage3[:, TRAJECTORY_CONTEXT_FEATURES], nav, derived]),
        "joint": np.column_stack([stage3, nav, derived]),
    }


def new_model(seed: int, branch: str) -> lgb.LGBMClassifier:
    leaves = {"static": 31, "trajectory": 23, "joint": 31}[branch]
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=360,
        learning_rate=0.025,
        num_leaves=leaves,
        max_depth=-1,
        min_child_samples=45,
        subsample=0.82,
        subsample_freq=1,
        colsample_bytree=0.78,
        reg_alpha=0.15,
        reg_lambda=0.35,
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
    )


def balanced_burden_weights(
    y: np.ndarray,
    utility: np.ndarray,
    delta: np.ndarray,
    rank: np.ndarray,
) -> np.ndarray:
    strata = utility.astype(np.int64) * 2 + y.astype(np.int64)
    counts = np.bincount(strata, minlength=4).astype(np.float64)
    weights = np.asarray([1.0 / max(counts[value], 1.0) for value in strata])
    weights /= max(np.mean(weights), EPS)
    boundary = np.exp(-np.abs(rank - 0.01) / 0.025)
    false_up_burden = ((delta > 0.0) & (y == 0)).astype(np.float64)
    fraud_recovery = ((delta > 0.0) & (y == 1)).astype(np.float64)
    return weights * (1.0 + 3.0 * boundary + 1.5 * false_up_burden + 0.75 * fraud_recovery)


def cross_fitted_predictions(
    matrices: dict[str, np.ndarray],
    y: np.ndarray,
    target: np.ndarray,
    sample_weight: np.ndarray,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, list[lgb.LGBMClassifier]]]:
    stratification = target.astype(np.int64) * 2 + y.astype(np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = {name: np.zeros(len(target), dtype=np.float64) for name in matrices}
    models: dict[str, list[lgb.LGBMClassifier]] = {name: [] for name in matrices}
    for fold, (fit, hold) in enumerate(splitter.split(np.zeros(len(target)), stratification)):
        for name, matrix in matrices.items():
            model = new_model(seed + 97 * fold, name)
            model.fit(matrix[fit], target[fit], sample_weight=sample_weight[fit])
            oof[name][hold] = model.predict_proba(matrix[hold])[:, 1]
            models[name].append(model)
    return oof, models


def fit_full_models(
    matrices: dict[str, np.ndarray],
    target: np.ndarray,
    sample_weight: np.ndarray,
    seed: int,
) -> dict[str, lgb.LGBMClassifier]:
    result: dict[str, lgb.LGBMClassifier] = {}
    for name, matrix in matrices.items():
        model = new_model(seed + 1009, name)
        model.fit(matrix, target, sample_weight=sample_weight)
        result[name] = model
    return result


def best_burden_threshold(
    target: np.ndarray, probability: np.ndarray, upward: np.ndarray
) -> tuple[float, float]:
    thresholds: list[float] = []
    for take in (upward, ~upward):
        precision, recall, candidate = precision_recall_curve(target[take], probability[take])
        if not len(candidate):
            thresholds.append(0.5)
            continue
        precision = precision[:-1]
        recall = recall[:-1]
        # Upward moves need higher precision because false promotion is costly.
        exponent = 1.5 if take is upward else 0.75
        score = (precision**exponent) * recall
        thresholds.append(float(candidate[int(np.argmax(score))]))
    return thresholds[0], thresholds[1]


def combine_probabilities(predictions: dict[str, np.ndarray], mode: str) -> np.ndarray:
    values = np.stack(
        [predictions["static"], predictions["trajectory"], predictions["joint"]], axis=0
    )
    if mode == "geometric":
        return np.exp(np.mean(np.log(np.clip(values, EPS, 1.0)), axis=0))
    if mode == "minimum":
        return np.min(values, axis=0)
    if mode == "weighted":
        return 0.2 * values[0] + 0.35 * values[1] + 0.45 * values[2]
    raise ValueError(mode)


def continuous_gate(
    probability: np.ndarray, delta: np.ndarray, up_threshold: float, down_threshold: float
) -> np.ndarray:
    threshold = np.where(delta >= 0.0, up_threshold, down_threshold)
    return np.clip((probability - threshold) / np.maximum(1.0 - threshold, EPS), 0.0, 1.0)


def core_certificate(nav: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return np.ones(len(nav), dtype=np.float64)
    sufficient = nav[:, 11]
    core_fraction = nav[:, 12]
    removal = nav[:, 13]
    soft = 0.35 + 0.25 * sufficient + 0.2 * core_fraction + 0.2 * np.tanh(4.0 * removal)
    if mode == "soft":
        return np.clip(soft, 0.25, 1.0)
    if mode == "strict":
        return np.clip(soft * (0.5 + 0.5 * sufficient), 0.1, 1.0)
    raise ValueError(mode)


def apply_head(
    data: dict[str, np.ndarray],
    utility_probability: np.ndarray,
    params: dict[str, float | str],
) -> tuple[np.ndarray, np.ndarray]:
    gate = continuous_gate(
        utility_probability,
        data["delta"],
        float(params["up_threshold"]),
        float(params["down_threshold"]),
    )
    gate *= core_certificate(data["nav_features"], str(params["core_mode"]))
    scale = np.where(
        data["delta"] >= 0.0,
        float(params["up_scale"]),
        float(params["down_scale"]),
    )
    score = sigmoid(data["base_logit"] + scale * gate * data["delta"])
    return score, gate


def select_oof_design(
    valid: dict[str, np.ndarray],
    oof: dict[str, np.ndarray],
    utility_target: np.ndarray,
) -> tuple[dict[str, float | str], dict[str, object]]:
    upward = valid["delta"] >= 0.0
    aggregation_scores: dict[str, float] = {}
    combined: dict[str, np.ndarray] = {}
    for mode in ("geometric", "minimum", "weighted"):
        probability = combine_probabilities(oof, mode)
        combined[mode] = probability
        aggregation_scores[mode] = float(average_precision_score(utility_target, probability))
    aggregation = max(aggregation_scores, key=aggregation_scores.get)
    probability = combined[aggregation]
    up_threshold, down_threshold = best_burden_threshold(utility_target, probability, upward)
    best = None
    for core_mode in ("none", "soft", "strict"):
        for up_scale in (0.5, 0.75, 1.0, 1.25, 1.5):
            for down_scale in (0.5, 0.75, 1.0, 1.25, 1.5):
                params: dict[str, float | str] = {
                    "aggregation": aggregation,
                    "up_threshold": up_threshold,
                    "down_threshold": down_threshold,
                    "up_scale": up_scale,
                    "down_scale": down_scale,
                    "core_mode": core_mode,
                }
                score, gate = apply_head(valid, probability, params)
                metrics = evaluate(valid["y"], score)
                query_take = valid["queried"]
                query_ap = average_precision_score(valid["y"][query_take], score[query_take])
                objective = float(metrics["ap"] + 0.5 * metrics["f1_at_1pct"] + 0.1 * query_ap)
                no_harm_penalty = max(
                    0.0,
                    float(evaluate(valid["y"], valid["base_probability"])["ap"])
                    - float(metrics["ap"]),
                )
                objective -= 2.0 * no_harm_penalty
                candidate = (objective, params, metrics, float(np.mean(gate[query_take])))
                if best is None or candidate[0] > best[0]:
                    best = candidate
    assert best is not None
    return best[1], {
        "aggregation_utility_ap": aggregation_scores,
        "selected_objective": best[0],
        "selected_validation_metrics": best[2],
        "selected_mean_query_gate": best[3],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage3-features", required=True)
    parser.add_argument("--stage3-scores", required=True)
    parser.add_argument("--feature-key", default="features")
    parser.add_argument("--base-score-key", default="stage3_probability")
    parser.add_argument("--transport-dir", required=True)
    parser.add_argument("--experiment-results", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    transport = Path(args.transport_dir)
    experiment = json.loads(Path(args.experiment_results).read_text(encoding="utf-8"))
    prior_boundary = float(experiment["prior"]["boundary_logit"])
    stage3_nodes, stage3_features, stage3_probability = load_stage3_artifacts(
        Path(args.stage3_features),
        Path(args.stage3_scores),
        args.feature_key,
        args.base_score_key,
    )
    valid = load_split(
        transport / "valid_scores.csv",
        transport / "trajectories_valid_consensus_transport_fixed.jsonl",
        transport / "valid_minimal_cores.jsonl",
        stage3_nodes,
        stage3_features,
        stage3_probability,
        prior_boundary,
    )
    test = load_split(
        transport / "test_scores.csv",
        transport / "trajectories_consensus_transport_fixed.jsonl",
        transport / "minimal_cores.jsonl",
        stage3_nodes,
        stage3_features,
        stage3_probability,
        prior_boundary,
    )
    valid_query = valid["queried"]
    test_query = test["queried"]
    valid_base_loss = point_log_loss(valid["y"], valid["base_probability"])
    valid_full = sigmoid(valid["base_logit"] + valid["delta"])
    valid_full_loss = point_log_loss(valid["y"], valid_full)
    utility_target = (valid_full_loss[valid_query] < valid_base_loss[valid_query]).astype(np.int64)
    valid_matrices_all = branch_matrices(valid)
    test_matrices_all = branch_matrices(test)
    valid_matrices = {name: matrix[valid_query] for name, matrix in valid_matrices_all.items()}
    test_matrices = {name: matrix[test_query] for name, matrix in test_matrices_all.items()}
    weights = balanced_burden_weights(
        valid["y"][valid_query],
        utility_target,
        valid["delta"][valid_query],
        valid["derived_features"][valid_query, 7],
    )
    oof_query, fold_models = cross_fitted_predictions(
        valid_matrices,
        valid["y"][valid_query],
        utility_target,
        weights,
        args.seed,
    )
    oof_full = {name: np.zeros(len(valid["y"]), dtype=np.float64) for name in oof_query}
    for name, values in oof_query.items():
        oof_full[name][valid_query] = values
    aggregation_ap = {
        mode: float(average_precision_score(utility_target, combine_probabilities(oof_query, mode)))
        for mode in ("geometric", "minimum", "weighted")
    }
    params: dict[str, float | str] = {"aggregation": max(aggregation_ap, key=aggregation_ap.get)}
    selection: dict[str, object] = {}
    probability_oof = np.zeros(len(valid["y"]), dtype=np.float64)
    probability_oof[valid_query] = combine_probabilities(oof_query, str(params["aggregation"]))
    up_threshold, down_threshold = best_burden_threshold(
        utility_target,
        probability_oof[valid_query],
        valid["delta"][valid_query] >= 0.0,
    )
    params["up_threshold"] = up_threshold
    params["down_threshold"] = down_threshold
    # Re-select only scale and certificate after thresholds are fixed by OOF.
    best = None
    for core_mode in ("none", "soft", "strict"):
        for up_scale in (0.5, 0.75, 1.0, 1.25, 1.5):
            for down_scale in (0.5, 0.75, 1.0, 1.25, 1.5):
                candidate = dict(params)
                candidate.update(core_mode=core_mode, up_scale=up_scale, down_scale=down_scale)
                score, gate = apply_head(valid, probability_oof, candidate)
                metrics = evaluate(valid["y"], score)
                query_ap = average_precision_score(valid["y"][valid_query], score[valid_query])
                value = float(metrics["ap"] + 0.5 * metrics["f1_at_1pct"] + 0.1 * query_ap)
                base_ap = float(evaluate(valid["y"], valid["base_probability"])["ap"])
                value -= 2.0 * max(0.0, base_ap - float(metrics["ap"]))
                row = (value, candidate, metrics, float(np.mean(gate[valid_query])))
                if best is None or row[0] > best[0]:
                    best = row
    assert best is not None
    params = best[1]
    selection.update(
        aggregation_utility_ap=aggregation_ap,
        selected_objective=best[0],
        selected_validation_metrics=best[2],
        selected_mean_query_gate=best[3],
    )

    final_models = fit_full_models(valid_matrices, utility_target, weights, args.seed)
    test_branch_probability = {
        name: model.predict_proba(test_matrices[name])[:, 1] for name, model in final_models.items()
    }
    test_utility = np.zeros(len(test["y"]), dtype=np.float64)
    test_utility[test_query] = combine_probabilities(
        test_branch_probability, str(params["aggregation"])
    )
    final_score, final_gate = apply_head(test, test_utility, params)
    fixed_score = sigmoid(test["base_logit"] + test["delta"])
    result = {
        "protocol": {
            "name": "Stage3-Anchored Counterfactual Decision Head",
            "acronym": "SACDH",
            "validation_oof_folds": 5,
            "test_labels_used_for_selection": False,
            "empty_trajectory_invariant": True,
            "direction_preserving": True,
            "stage3_backbone_frozen": True,
        },
        "data": {
            "valid_nodes": int(len(valid["y"])),
            "valid_queries": int(np.sum(valid_query)),
            "test_nodes": int(len(test["y"])),
            "test_queries": int(np.sum(test_query)),
            "utility_positive_fraction": float(np.mean(utility_target)),
        },
        "selection": selection,
        "selected_parameters": params,
        "utility_oof": {
            name: {
                "roc_auc": float(roc_auc_score(utility_target, prediction)),
                "ap": float(average_precision_score(utility_target, prediction)),
            }
            for name, prediction in oof_query.items()
        },
        "test": {
            "legacy_stage3": evaluate(test["y"], test["base_probability"]),
            "fixed_transport_residual": evaluate(test["y"], fixed_score),
            "sacdh": evaluate(test["y"], final_score),
            "mean_query_gate": float(np.mean(final_gate[test_query])),
            "accepted_query_rate": float(np.mean(final_gate[test_query] > 0.0)),
        },
    }
    (output / "sacdh_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        output / "sacdh_test_scores.npz",
        node_id=test["node"],
        y=test["y"],
        stage3=test["base_probability"].astype(np.float32),
        fixed_transport=fixed_score.astype(np.float32),
        sacdh=final_score.astype(np.float32),
        gate=final_gate.astype(np.float32),
        transport_residual=test["delta"].astype(np.float32),
    )
    joblib.dump(final_models, output / "sacdh_models.joblib", compress=3)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
