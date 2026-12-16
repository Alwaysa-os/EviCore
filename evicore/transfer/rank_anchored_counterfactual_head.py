from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from evicore.transfer.stage3_anchored_counterfactual_head import (
    balanced_burden_weights,
    branch_matrices,
    combine_probabilities,
    cross_fitted_predictions,
    fit_full_models,
    load_split,
    load_stage3_artifacts,
)
from evicore.transfer.three_classifier_heads import evaluate, read_jsonl, sigmoid


def topk_boundary_logit(data: dict[str, np.ndarray], rate: float = 0.01) -> float:
    k = max(1, int(np.ceil(len(data["y"]) * rate)))
    return float(np.partition(data["base_logit"], -k)[-k])


def rank_core_context(
    data: dict[str, np.ndarray],
    trajectory_path: Path,
    core_path: Path,
) -> np.ndarray:
    trajectories = read_jsonl(trajectory_path)
    cores = read_jsonl(core_path)
    boundary = topk_boundary_logit(data)
    context = np.zeros((len(data["y"]), 8), dtype=np.float32)
    for row in np.flatnonzero(data["queried"]):
        node = int(data["node"][row])
        trajectory = trajectories.get(node, {})
        core = cores.get(node, {})
        prior_logit = float(trajectory.get("prior_logit", 0.0))
        core_logit = float(core.get("core_logit", prior_logit))
        core_residual = core_logit - prior_logit
        base = float(data["base_logit"][row])
        full = base + float(data["delta"][row])
        core_score = base + core_residual
        base_member = base >= boundary
        full_member = full >= boundary
        core_member = core_score >= boundary
        context[row] = np.asarray(
            [
                base - boundary,
                abs(base - boundary),
                full - boundary,
                core_score - boundary,
                core_residual,
                float(full_member == core_member),
                float(base_member != full_member),
                float(core.get("sufficient", False)),
            ],
            dtype=np.float32,
        )
    return context


def rank_weights(data: dict[str, np.ndarray], utility: np.ndarray, query: np.ndarray) -> np.ndarray:
    y = data["y"][query]
    delta = data["delta"][query]
    rank = data["derived_features"][query, 7]
    base = balanced_burden_weights(y, utility, delta, rank)
    boundary = np.exp(-np.abs(rank - 0.01) / 0.0125)
    top_region = (rank <= 0.05).astype(np.float64)
    upward_normal = ((delta > 0.0) & (y == 0)).astype(np.float64)
    upward_fraud = ((delta > 0.0) & (y == 1)).astype(np.float64)
    return base * (
        1.0 + 14.0 * boundary + 3.0 * top_region + 2.0 * upward_normal + 1.0 * upward_fraud
    )


def core_multiplier(data: dict[str, np.ndarray], rank_core: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return np.ones(len(data["y"]), dtype=np.float64)
    nav = data["nav_features"]
    core_strength = np.tanh(4.0 * np.abs(nav[:, 13]))
    preserves_rank = rank_core[:, 5]
    changes_membership = rank_core[:, 6]
    sufficient = rank_core[:, 7]
    if mode == "soft":
        return np.clip(
            0.55 + 0.15 * core_strength + 0.15 * preserves_rank + 0.15 * sufficient,
            0.35,
            1.0,
        )
    if mode == "rank_proof":
        return np.clip(
            0.35
            + 0.2 * core_strength
            + 0.2 * preserves_rank
            + 0.15 * sufficient
            + 0.1 * changes_membership,
            0.25,
            1.0,
        )
    raise ValueError(mode)


def hard_apply(
    data: dict[str, np.ndarray],
    probability: np.ndarray,
    rank_core: np.ndarray,
    params: dict[str, float | str],
) -> tuple[np.ndarray, np.ndarray]:
    threshold = np.where(
        data["delta"] >= 0.0,
        float(params["up_threshold"]),
        float(params["down_threshold"]),
    )
    accepted = (probability >= threshold) & data["queried"]
    proof = core_multiplier(data, rank_core, str(params["core_mode"]))
    gate = accepted.astype(np.float64) * proof
    scale = np.where(
        data["delta"] >= 0.0,
        float(params["up_scale"]),
        float(params["down_scale"]),
    )
    score = sigmoid(data["base_logit"] + scale * gate * data["delta"])
    return score, gate


def ranking_objective(y: np.ndarray, score: np.ndarray) -> float:
    metrics = evaluate(y, score)
    return float(
        2.0 * metrics["ap"]
        + metrics["f1_at_1pct"]
        + 0.35 * metrics["recall_at_1pct"]
        + 0.05 * metrics["roc_auc"]
    )


def candidate_thresholds(probability: np.ndarray, upward: np.ndarray) -> list[tuple[float, float]]:
    quantiles = (0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
    up_values = np.unique(np.quantile(probability[upward], quantiles))
    down_values = np.unique(np.quantile(probability[~upward], quantiles))
    return [(float(up), float(down)) for up in up_values for down in down_values]


def shortlist_thresholds(
    probability: np.ndarray,
    utility: np.ndarray,
    upward: np.ndarray,
    weights: np.ndarray,
) -> list[tuple[float, float]]:
    rows: list[tuple[float, float, float]] = []
    for up, down in candidate_thresholds(probability, upward):
        accepted = probability >= np.where(upward, up, down)
        correct = accepted & (utility == 1)
        harmful = accepted & (utility == 0)
        missed = ~accepted & (utility == 1)
        value = float(
            np.sum(weights[correct])
            - 1.5 * np.sum(weights[harmful])
            - 0.2 * np.sum(weights[missed])
        )
        rows.append((value, up, down))
    rows.sort(reverse=True)
    return [(up, down) for _, up, down in rows[:12]]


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
    nodes, features, probability = load_stage3_artifacts(
        Path(args.stage3_features),
        Path(args.stage3_scores),
        args.feature_key,
        args.base_score_key,
    )
    valid = load_split(
        transport / "valid_scores.csv",
        transport / "trajectories_valid_consensus_transport_fixed.jsonl",
        transport / "valid_minimal_cores.jsonl",
        nodes,
        features,
        probability,
        prior_boundary,
    )
    test = load_split(
        transport / "test_scores.csv",
        transport / "trajectories_consensus_transport_fixed.jsonl",
        transport / "minimal_cores.jsonl",
        nodes,
        features,
        probability,
        prior_boundary,
    )
    valid_rank_core = rank_core_context(
        valid,
        transport / "trajectories_valid_consensus_transport_fixed.jsonl",
        transport / "valid_minimal_cores.jsonl",
    )
    test_rank_core = rank_core_context(
        test,
        transport / "trajectories_consensus_transport_fixed.jsonl",
        transport / "minimal_cores.jsonl",
    )
    valid_query = valid["queried"]
    test_query = test["queried"]
    utility = (
        valid["delta"][valid_query] * (2.0 * valid["y"][valid_query].astype(np.float64) - 1.0) > 0.0
    ).astype(np.int64)
    valid_matrix_all = branch_matrices(valid)
    test_matrix_all = branch_matrices(test)
    for name in valid_matrix_all:
        valid_matrix_all[name] = np.column_stack([valid_matrix_all[name], valid_rank_core])
        test_matrix_all[name] = np.column_stack([test_matrix_all[name], test_rank_core])
    valid_matrix = {name: matrix[valid_query] for name, matrix in valid_matrix_all.items()}
    test_matrix = {name: matrix[test_query] for name, matrix in test_matrix_all.items()}
    weights = rank_weights(valid, utility, valid_query)
    oof_query, _ = cross_fitted_predictions(
        valid_matrix,
        valid["y"][valid_query],
        utility,
        weights,
        args.seed,
    )
    aggregation_ap = {
        mode: float(average_precision_score(utility, combine_probabilities(oof_query, mode)))
        for mode in ("geometric", "minimum", "weighted")
    }
    aggregation = max(aggregation_ap, key=aggregation_ap.get)
    oof_probability_query = combine_probabilities(oof_query, aggregation)
    upward_query = valid["delta"][valid_query] >= 0.0
    threshold_pairs = shortlist_thresholds(oof_probability_query, utility, upward_query, weights)
    oof_probability = np.zeros(len(valid["y"]), dtype=np.float64)
    oof_probability[valid_query] = oof_probability_query
    base_metrics = evaluate(valid["y"], valid["base_probability"])
    best = None
    for up_threshold, down_threshold in threshold_pairs:
        for core_mode in ("none", "soft", "rank_proof"):
            for up_scale in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
                for down_scale in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
                    params: dict[str, float | str] = {
                        "aggregation": aggregation,
                        "up_threshold": up_threshold,
                        "down_threshold": down_threshold,
                        "up_scale": up_scale,
                        "down_scale": down_scale,
                        "core_mode": core_mode,
                    }
                    score, gate = hard_apply(valid, oof_probability, valid_rank_core, params)
                    metrics = evaluate(valid["y"], score)
                    value = ranking_objective(valid["y"], score)
                    value -= 3.0 * max(0.0, float(base_metrics["ap"]) - float(metrics["ap"]))
                    row = (
                        value,
                        params,
                        metrics,
                        float(np.mean(gate[valid_query] > 0.0)),
                    )
                    if best is None or row[0] > best[0]:
                        best = row
    assert best is not None
    params = best[1]
    models = fit_full_models(valid_matrix, utility, weights, args.seed)
    test_branch = {
        name: model.predict_proba(test_matrix[name])[:, 1] for name, model in models.items()
    }
    test_probability = np.zeros(len(test["y"]), dtype=np.float64)
    test_probability[test_query] = combine_probabilities(test_branch, aggregation)
    final_score, final_gate = hard_apply(test, test_probability, test_rank_core, params)
    fixed_score = sigmoid(test["base_logit"] + test["delta"])
    result = {
        "protocol": {
            "name": "Rank-Anchored Counterfactual Decision Head",
            "acronym": "Rank-SACDH",
            "query_scheduler": experiment["config"]["evaluation"]["query_scheduler"],
            "validation_oof_folds": 5,
            "test_labels_used_for_selection": False,
            "hard_burden_of_proof": True,
            "stage3_topk_anchored": True,
            "rank_core_certificate": True,
        },
        "data": {
            "valid_queries": int(np.sum(valid_query)),
            "valid_query_positives": int(np.sum(valid["y"][valid_query] == 1)),
            "test_queries": int(np.sum(test_query)),
            "test_query_positives": int(np.sum(test["y"][test_query] == 1)),
            "utility_positive_fraction": float(np.mean(utility)),
        },
        "selection": {
            "aggregation_utility_ap": aggregation_ap,
            "selected_objective": best[0],
            "validation_metrics": best[2],
            "validation_accept_rate": best[3],
            "selected_parameters": params,
        },
        "utility_oof": {
            name: {
                "roc_auc": float(roc_auc_score(utility, prediction)),
                "ap": float(average_precision_score(utility, prediction)),
            }
            for name, prediction in oof_query.items()
        },
        "test": {
            "legacy_stage3": evaluate(test["y"], test["base_probability"]),
            "fixed_transport": evaluate(test["y"], fixed_score),
            "rank_sacdh": evaluate(test["y"], final_score),
            "test_accept_rate": float(np.mean(final_gate[test_query] > 0.0)),
            "test_mean_gate": float(np.mean(final_gate[test_query])),
        },
    }
    (output / "rank_sacdh_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        output / "rank_sacdh_test_scores.npz",
        node_id=test["node"],
        y=test["y"],
        stage3=test["base_probability"].astype(np.float32),
        fixed_transport=fixed_score.astype(np.float32),
        rank_sacdh=final_score.astype(np.float32),
        gate=final_gate.astype(np.float32),
        transport_residual=test["delta"].astype(np.float32),
    )
    joblib.dump(models, output / "rank_sacdh_models.joblib", compress=3)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
