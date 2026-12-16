"""Temporal-Adaptive Boundary-Contribution Core Transport (TA-BCCT).

Fit separate gain predictors for retained and residual evidence. Apply the
core update first and bound the residual adjustment near the queue boundary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from evicore.transfer.stage3_anchored_counterfactual_head import (
    branch_matrices,
    load_split,
    load_stage3_artifacts,
)
from evicore.transfer.three_classifier_heads import EPS, evaluate, read_jsonl, sigmoid


def logit_probability(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(values) - np.log1p(-values)


def topk_boundary_logit(data: dict[str, np.ndarray], rate: float = 0.01) -> float:
    k = max(1, int(np.ceil(len(data["y"]) * rate)))
    return float(np.partition(data["base_logit"], -k)[-k])


def boundary_loss(y: np.ndarray, scores: np.ndarray, boundary: float) -> np.ndarray:
    signed = (2.0 * np.asarray(y, dtype=np.float64) - 1.0) * (
        np.asarray(scores, dtype=np.float64) - float(boundary)
    )
    return np.logaddexp(0.0, -signed)


def pairwise_boundary_gain(
    y: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    boundary: float,
    query: np.ndarray,
    peer_limit: int = 256,
    seed: int = 7,
) -> np.ndarray:
    """Measure pairwise loss reduction against fixed opposite-class validation scores."""
    y = np.asarray(y, dtype=np.int64)
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    result = np.zeros(len(y), dtype=np.float64)
    rng = np.random.default_rng(seed)
    # Peers span the full pool. The boundary argument does not restrict sampling.
    peers: dict[int, np.ndarray] = {}
    for label in (0, 1):
        opposite = np.flatnonzero(y == label)
        take = min(len(opposite), max(1, int(peer_limit)))
        if len(opposite) > take:
            selected = rng.choice(opposite, take, replace=False)
        else:
            selected = opposite
        peers[label] = before[selected]
    for row in np.flatnonzero(query):
        label = int(y[row])
        peer_scores = peers[1 - label]
        signed_before = (2 * label - 1) * (before[row] - peer_scores)
        signed_after = (2 * label - 1) * (after[row] - peer_scores)
        before_loss = float(np.mean(np.logaddexp(0.0, -signed_before)))
        after_loss = float(np.mean(np.logaddexp(0.0, -signed_after)))
        result[row] = before_loss - after_loss
    return result


def read_core_residuals(
    data: dict[str, np.ndarray], trajectory_path: Path, core_path: Path
) -> dict[str, np.ndarray]:
    trajectories = read_jsonl(trajectory_path)
    cores = read_jsonl(core_path)
    core_residual = np.zeros(len(data["y"]), dtype=np.float64)
    noncore_residual = np.zeros(len(data["y"]), dtype=np.float64)
    core_removal = np.zeros(len(data["y"]), dtype=np.float64)
    core_available = np.zeros(len(data["y"]), dtype=np.float64)
    core_sufficient = np.zeros(len(data["y"]), dtype=np.float64)
    core_fraction = np.zeros(len(data["y"]), dtype=np.float64)
    for row in np.flatnonzero(data["queried"]):
        node = int(data["node"][row])
        trajectory = trajectories.get(node, {})
        core = cores.get(node, {})
        prior = float(trajectory.get("prior_logit", 0.0))
        core_logit = float(core.get("core_logit", prior))
        core_value = core_logit - prior
        # The CSV transport score is the authoritative downstream response.
        # The trajectory endpoint can use a different calibrated coefficient,
        # especially under temporal drift; using it here breaks residual
        # conservation.  Keep the trajectory endpoint only as a diagnostic.
        full_value = float(data["delta"][row])
        core_residual[row] = core_value
        noncore_residual[row] = full_value - core_value
        core_removal[row] = abs(float(core.get("core_removal_delta", 0.0)))
        core_sufficient[row] = float(core.get("sufficient", False))
        if core.get("paper_fallback", False):
            # A sufficient prior may leave an available core with zero actions.
            core_available[row] = core_sufficient[row]
            if not core_sufficient[row] and (core.get("core_indices") or core_value != 0.0):
                raise ValueError(f"Failed ledger retained core evidence for node {node}")
        else:
            core_available[row] = float(len(core.get("core_indices", [])) > 0)
        core_fraction[row] = float(
            len(core.get("core_indices", []))
            / max(1, len(core.get("core_indices", [])) + len(core.get("noncore_indices", [])))
        )
    return {
        "core_residual": core_residual,
        "noncore_residual": noncore_residual,
        "core_removal": core_removal,
        "core_available": core_available,
        "core_sufficient": core_sufficient,
        "core_fraction": core_fraction,
    }


def augment_data(
    data: dict[str, np.ndarray], trajectory_path: Path, core_path: Path
) -> dict[str, np.ndarray]:
    result = dict(data)
    result.update(read_core_residuals(data, trajectory_path, core_path))
    result.update(temporal_path_features(data, trajectory_path, core_path))
    result["core_logit"] = data["base_logit"] + result["core_residual"]
    result["full_logit"] = data["base_logit"] + data["delta"]
    return result


def attach_time_steps(
    data: dict[str, np.ndarray], feature_path: Path, stage3_nodes: np.ndarray
) -> dict[str, np.ndarray]:
    """Attach a node-aligned time covariate without using labels.

    Elliptic stores an explicit time step while DGraphFin does not.  The
    absence of a time field is represented by a constant zero vector, so the
    same controller remains usable on both datasets.
    """
    result = dict(data)
    archive = np.load(feature_path)
    if "time_step" not in archive:
        result["time_step"] = np.zeros(len(data["node"]), dtype=np.float64)
        return result
    values = np.asarray(archive["time_step"], dtype=np.float64).reshape(-1)
    if "node_ids" in archive:
        feature_nodes = np.asarray(archive["node_ids"], dtype=np.int64)
        positions = np.searchsorted(feature_nodes, data["node"])
        if np.any(positions >= len(feature_nodes)) or not np.array_equal(
            feature_nodes[positions], data["node"]
        ):
            raise ValueError("Time-step archive is not aligned with split nodes")
        result["time_step"] = values[positions]
    else:
        result["time_step"] = values[data["node"]]
    return result


def temporal_path_features(
    data: dict[str, np.ndarray], trajectory_path: Path, core_path: Path
) -> dict[str, np.ndarray]:
    """Extract multi-step path geometry for iterative core trust.

    These features describe how the evidence path reaches its endpoint:
    direction stability, oscillation, progress concentration, uncertainty and
    redundancy.  They are computed from the trajectory ledger only and do not
    access labels from the target split.
    """
    trajectories = read_jsonl(trajectory_path)
    cores = read_jsonl(core_path)
    names = (
        "path_steps",
        "path_stability",
        "path_consistency",
        "path_progress_ratio",
        "path_last_fraction",
        "path_flip_rate",
        "path_redundancy",
        "path_entropy_gain",
        "path_uncertainty",
        "path_core_sum",
        "path_core_agreement",
        "path_temporal_slope",
    )
    values = {name: np.zeros(len(data["y"]), dtype=np.float64) for name in names}
    for row in np.flatnonzero(data["queried"]):
        node = int(data["node"][row])
        trajectory = trajectories.get(node, {})
        core = cores.get(node, {})
        ledger = trajectory.get("ledger", [])
        increments = np.asarray(
            [float(step.get("evidence_increment", 0.0)) for step in ledger],
            dtype=np.float64,
        )
        if not len(increments):
            continue
        abs_inc = np.abs(increments)
        final = float(trajectory.get("final_logit", trajectory.get("prior_logit", 0.0))) - float(
            trajectory.get("prior_logit", 0.0)
        )
        signs = np.sign(increments)
        stability = abs(np.sum(increments)) / max(np.sum(abs_inc), EPS)
        consistency = float(np.mean(signs == np.sign(final))) if final else 0.0
        core_indices = [int(i) for i in core.get("core_indices", []) if int(i) < len(increments)]
        core_sum = float(np.sum(increments[core_indices])) if core_indices else 0.0
        path_steps = float(len(increments))
        cumulative = np.cumsum(increments)
        last_fraction = abs_inc[-1] / max(float(np.mean(abs_inc)), EPS)
        flip_rate = float(np.mean(signs[1:] != signs[:-1])) if len(signs) > 1 else 0.0
        progress_ratio = abs(final) / max(float(np.sum(abs_inc)), EPS)
        redundancy = np.asarray(
            [float(step.get("redundancy", 0.0)) for step in ledger], dtype=np.float64
        )
        entropy = np.asarray(
            [float(step.get("entropy_reduction", 0.0)) for step in ledger], dtype=np.float64
        )
        uncertainty = np.asarray(
            [float(step.get("predicted_uncertainty", 0.0)) for step in ledger], dtype=np.float64
        )
        # A negative slope means later actions are weakening the initial move;
        # this is a useful drift signal for the iterative controller.
        step_index = np.arange(len(increments), dtype=np.float64)
        slope = float(np.polyfit(step_index, cumulative, 1)[0]) if len(increments) > 1 else final
        values["path_steps"][row] = path_steps
        values["path_stability"][row] = stability
        values["path_consistency"][row] = consistency
        values["path_progress_ratio"][row] = progress_ratio
        values["path_last_fraction"][row] = last_fraction
        values["path_flip_rate"][row] = flip_rate
        values["path_redundancy"][row] = float(np.mean(redundancy))
        values["path_entropy_gain"][row] = float(np.sum(entropy))
        values["path_uncertainty"][row] = float(np.mean(uncertainty))
        values["path_core_sum"][row] = core_sum
        values["path_core_agreement"][row] = abs(core_sum) / max(abs(final), EPS)
        values["path_temporal_slope"][row] = slope
    return values


def contribution_features(
    data: dict[str, np.ndarray], rank_core: np.ndarray, boundary: float
) -> np.ndarray:
    z0 = data["base_logit"]
    zc = data["core_logit"]
    zf = data["full_logit"]
    dc = data["core_residual"]
    dn = data["noncore_residual"]
    margin = z0 - boundary
    core_margin = zc - boundary
    full_margin = zf - boundary
    # All terms are scale-free or relative to the current boundary.  This is
    # important when the label prevalence and logit calibration drift over time.
    decomposition = np.column_stack(
        [
            margin,
            np.abs(margin),
            core_margin,
            full_margin,
            dc,
            dn,
            np.abs(dc),
            np.abs(dn),
            np.sign(dc),
            np.sign(dn),
            data["core_removal"],
            data["core_available"],
            data["core_sufficient"],
            data["core_fraction"],
            rank_core[:, 5],
            rank_core[:, 6],
            rank_core[:, 7],
            data.get("time_norm", np.zeros(len(data["y"]))),
            data.get("time_gap", np.zeros(len(data["y"]))),
            data["path_steps"],
            data["path_stability"],
            data["path_consistency"],
            data["path_progress_ratio"],
            data["path_last_fraction"],
            data["path_flip_rate"],
            data["path_redundancy"],
            data["path_entropy_gain"],
            data["path_uncertainty"],
            data["path_core_sum"],
            data["path_core_agreement"],
            data["path_temporal_slope"],
        ]
    )
    return np.nan_to_num(decomposition, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)


def make_matrices(
    data: dict[str, np.ndarray], rank_core: np.ndarray, boundary: float
) -> dict[str, np.ndarray]:
    base = branch_matrices(data)
    extra = np.column_stack([rank_core, contribution_features(data, rank_core, boundary)])
    return {
        name: np.column_stack([matrix, extra]).astype(np.float32) for name, matrix in base.items()
    }


def new_regressor(seed: int, branch: str) -> lgb.LGBMRegressor:
    leaves = {"static": 23, "trajectory": 19, "joint": 27}[branch]
    return lgb.LGBMRegressor(
        objective="huber",
        n_estimators=300,
        learning_rate=0.025,
        num_leaves=leaves,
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


def regression_weights(
    y: np.ndarray, core_gain: np.ndarray, boundary_margin: np.ndarray
) -> np.ndarray:
    sign = (core_gain >= 0.0).astype(np.int64) * 2 + np.asarray(y, dtype=np.int64)
    counts = np.bincount(sign, minlength=4).astype(np.float64)
    weights = np.asarray([1.0 / max(counts[value], 1.0) for value in sign])
    boundary = np.exp(-np.abs(boundary_margin) / 0.35)
    weights *= 1.0 + 5.0 * boundary + 2.0 * np.minimum(1.0, np.abs(core_gain))
    return weights / max(np.mean(weights), EPS)


def fit_oof_regressors(
    matrices: dict[str, np.ndarray],
    y: np.ndarray,
    core_target: np.ndarray,
    noncore_target: np.ndarray,
    weights: np.ndarray,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, list[tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]]]]:
    strata = (core_target >= 0.0).astype(np.int64) * 2 + np.asarray(y, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_core = {name: np.zeros(len(y), dtype=np.float64) for name in matrices}
    oof_noncore = {name: np.zeros(len(y), dtype=np.float64) for name in matrices}
    models: dict[str, list[tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]]] = {
        name: [] for name in matrices
    }
    for fold, (fit, hold) in enumerate(splitter.split(np.zeros(len(y)), strata)):
        for name, matrix in matrices.items():
            core_model = new_regressor(seed + 101 * fold, name)
            noncore_model = new_regressor(seed + 101 * fold + 17, name)
            core_model.fit(matrix[fit], core_target[fit], sample_weight=weights[fit])
            noncore_model.fit(matrix[fit], noncore_target[fit], sample_weight=weights[fit])
            oof_core[name][hold] = core_model.predict(matrix[hold])
            oof_noncore[name][hold] = noncore_model.predict(matrix[hold])
            models[name].append((core_model, noncore_model))
    return {"core": oof_core, "noncore": oof_noncore}, models


def fit_full_regressors(
    matrices: dict[str, np.ndarray],
    core_target: np.ndarray,
    noncore_target: np.ndarray,
    weights: np.ndarray,
    seed: int,
) -> dict[str, tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]]:
    result: dict[str, tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]] = {}
    for name, matrix in matrices.items():
        core_model = new_regressor(seed + 5009, name)
        noncore_model = new_regressor(seed + 5026, name)
        core_model.fit(matrix, core_target, sample_weight=weights)
        noncore_model.fit(matrix, noncore_target, sample_weight=weights)
        result[name] = (core_model, noncore_model)
    return result


def combine_predictions(predictions: dict[str, np.ndarray]) -> np.ndarray:
    values = np.stack(
        [predictions["static"], predictions["trajectory"], predictions["joint"]], axis=0
    )
    return 0.2 * values[0] + 0.35 * values[1] + 0.45 * values[2]


def positive_confidence(prediction: np.ndarray, threshold: float, temperature: float) -> np.ndarray:
    temperature = max(float(temperature), 1e-3)
    return sigmoid((np.asarray(prediction, dtype=np.float64) - threshold) / temperature)


def iterative_core_quality(data: dict[str, np.ndarray]) -> np.ndarray:
    """Unlabeled certificate for whether a multi-step core is stable enough."""
    stability = np.clip(data["path_stability"], 0.0, 1.0)
    consistency = np.clip(data["path_consistency"], 0.0, 1.0)
    sufficient = np.clip(data["core_sufficient"], 0.0, 1.0)
    redundancy = np.clip(data["path_redundancy"], 0.0, 1.0)
    uncertainty = np.clip(data["path_uncertainty"], 0.0, 1.0)
    agreement = np.clip(data["path_core_agreement"], 0.0, 2.0) / 2.0
    quality = (
        0.25
        + 0.25 * stability
        + 0.20 * consistency
        + 0.15 * sufficient
        + 0.15 * agreement
        - 0.15 * redundancy
        - 0.10 * uncertainty
    )
    return np.clip(quality, 0.10, 1.0)


def shift_features(data: dict[str, np.ndarray]) -> np.ndarray:
    """Low-dimensional unlabeled covariates used for temporal density ratios."""
    matrix = np.column_stack(
        [
            data["base_logit"],
            data["delta"],
            data["core_residual"],
            data["noncore_residual"],
            data["derived_features"][:, 7],
            data["core_available"],
            data["core_sufficient"],
            data["path_stability"],
            data["path_consistency"],
            data["path_redundancy"],
            data["path_uncertainty"],
            data.get("time_norm", np.zeros(len(data["y"]))),
        ]
    )
    return np.nan_to_num(matrix, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float64)


def temporal_density_weights(
    valid: dict[str, np.ndarray], test: dict[str, np.ndarray], seed: int
) -> tuple[np.ndarray, dict[str, float]]:
    """Estimate p(test covariates) / p(valid covariates) without test labels."""
    valid_x = shift_features(valid)[valid["queried"]]
    test_x = shift_features(test)[test["queried"]]
    if len(valid_x) < 20 or len(test_x) < 20:
        return np.ones(len(valid_x), dtype=np.float64), {"domain_auc": 0.5, "mean_ratio": 1.0}
    combined = np.vstack([valid_x, test_x])
    mean = np.mean(combined, axis=0)
    scale = np.std(combined, axis=0)
    scale[scale < 1e-6] = 1.0
    combined = (combined - mean) / scale
    domain_y = np.concatenate(
        [np.zeros(len(valid_x), dtype=np.int64), np.ones(len(test_x), dtype=np.int64)]
    )
    domain = LogisticRegression(C=0.25, max_iter=300, class_weight="balanced", random_state=seed)
    domain.fit(combined, domain_y)
    p_test = np.clip(domain.predict_proba(combined[: len(valid_x)])[:, 1], 0.02, 0.98)
    odds = p_test / (1.0 - p_test)
    prior_odds = len(test_x) / max(len(valid_x), 1)
    ratio = np.clip(odds / max(prior_odds, EPS), 0.35, 3.0)
    ratio /= max(float(np.mean(ratio)), EPS)
    try:
        domain_auc = float(roc_auc_score(domain_y, domain.predict_proba(combined)[:, 1]))
    except ValueError:
        domain_auc = 0.5
    return ratio.astype(np.float64), {"domain_auc": domain_auc, "mean_ratio": float(np.mean(ratio))}


def boundary_safe_delta(
    data: dict[str, np.ndarray], raw_delta: np.ndarray, boundary: float, margin: float
) -> np.ndarray:
    """Cap a response at a small safe margin beyond the current alert boundary."""
    direction = np.sign(raw_delta)
    target = float(boundary) + direction * float(max(margin, 0.0))
    distance = direction * (target - data["base_logit"])
    allowed = np.maximum(distance, 0.0)
    return direction * np.minimum(np.abs(raw_delta), allowed)


def apply_controller(
    data: dict[str, np.ndarray],
    core_density: np.ndarray,
    noncore_density: np.ndarray,
    params: dict[str, float],
    boundary: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    core_conf = positive_confidence(core_density, params["core_threshold"], params["temperature"])
    noncore_conf = positive_confidence(
        noncore_density, params["noncore_threshold"], params["temperature"]
    )
    core_conf *= data["core_available"] * (0.5 + 0.5 * data["core_sufficient"])
    mode = params.get("core_gate_mode", "mandatory")
    quality = iterative_core_quality(data)
    # Mandatory mode is retained as the v5 reference.  Iterative mode uses a
    # continuous, path-derived trust instead of a dataset-level hard switch.
    if mode == "mandatory":
        core_alpha = (
            params["core_scale"] * float(params.get("core_trust", 1.0)) * data["core_available"]
        )
    elif mode == "iterative":
        core_alpha = (
            params["core_scale"]
            * float(params.get("core_trust", 1.0))
            * data["core_available"]
            * (0.35 + 0.65 * quality)
            * (0.55 + 0.45 * core_conf)
        )
    else:
        core_alpha = params["core_scale"] * core_conf
    noncore_alpha = params["noncore_scale"] * noncore_conf
    core_delta = core_alpha * data["core_residual"]
    # The pool cutoff stays fixed. The post-core distance controls repair strength,
    # while the original anchor determines the directional cap on the repair.
    core_logit_after = data["base_logit"] + core_delta
    focus = np.exp(
        -np.abs(core_logit_after - boundary)
        / max(0.15, float(params.get("repair_temperature", 0.35)))
    )
    focus = np.clip(focus, 0.10, 1.0)
    repair_focus = float(params.get("repair_focus", 0.65))
    repair_gate = (1.0 - repair_focus) + repair_focus * focus
    repair_delta = noncore_alpha * repair_gate * data["noncore_residual"]
    safe_repair = boundary_safe_delta(data, repair_delta, boundary, params["boundary_margin"])
    transport_scale = float(params.get("transport_scale", 1.0))
    safe = transport_scale * (core_delta + safe_repair)
    score = sigmoid(data["base_logit"] + safe)
    details = {
        "core_confidence": core_conf,
        "noncore_confidence": noncore_conf,
        "core_alpha": core_alpha,
        "noncore_alpha": noncore_alpha,
        "raw_delta": core_delta + repair_delta,
        "safe_delta": safe,
        "core_delta": core_delta,
        "repair_delta": safe_repair,
        "transport_scale": np.full(len(data["y"]), transport_scale, dtype=np.float64),
        "core_quality": quality,
        "boundary_focus": focus,
    }
    return score, details


def net_boundary_moves(y: np.ndarray, before: np.ndarray, after: np.ndarray) -> dict[str, int]:
    k = max(1, int(np.ceil(len(y) * 0.01)))
    before_idx = np.argsort(-before, kind="stable")[:k]
    after_idx = np.argsort(-after, kind="stable")[:k]
    before_top = np.zeros(len(y), dtype=bool)
    after_top = np.zeros(len(y), dtype=bool)
    before_top[before_idx] = True
    after_top[after_idx] = True
    result = {
        "positive_promoted": int(np.sum((y == 1) & ~before_top & after_top)),
        "positive_demoted": int(np.sum((y == 1) & before_top & ~after_top)),
        "negative_promoted": int(np.sum((y == 0) & ~before_top & after_top)),
        "negative_demoted": int(np.sum((y == 0) & before_top & ~after_top)),
    }
    result["net_correct"] = int(
        result["positive_promoted"]
        + result["negative_demoted"]
        - result["positive_demoted"]
        - result["negative_promoted"]
    )
    return result


def candidate_parameters(
    core_prediction: np.ndarray, noncore_prediction: np.ndarray, boundary_scale: float
) -> list[dict[str, float]]:
    core_thresholds = np.unique(np.quantile(core_prediction, [0.35, 0.5, 0.65]))
    noncore_thresholds = np.unique(np.quantile(noncore_prediction, [0.35, 0.5, 0.65]))
    rows: list[dict[str, float]] = []
    for core_threshold in core_thresholds:
        for noncore_threshold in noncore_thresholds:
            for core_scale in (0.8, 1.0, 1.2, 1.4):
                for noncore_scale in (0.0, 0.25, 0.5, 0.75, 1.0):
                    for margin in (0.05, 0.10, 0.20):
                        for mode in ("mandatory", "iterative"):
                            for repair_focus in (0.0, 0.65, 1.0):
                                rows.append(
                                    {
                                        "core_threshold": float(core_threshold),
                                        "noncore_threshold": float(noncore_threshold),
                                        "core_scale": core_scale,
                                        "core_gate_mode": mode,
                                        "noncore_scale": noncore_scale,
                                        "boundary_margin": float(margin * boundary_scale),
                                        "temperature": max(0.025, 0.25 * boundary_scale),
                                        "repair_focus": repair_focus,
                                        "repair_temperature": 0.35,
                                    }
                                )
    return rows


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
    parser.add_argument(
        "--adaptation-mode",
        choices=("transductive", "no_density", "inductive"),
        default="transductive",
        help=(
            "transductive uses density weighting and drift abstention; "
            "no_density disables density-ratio regression weights; "
            "inductive disables all test-covariate adaptation"
        ),
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, object]:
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
    valid = augment_data(
        load_split(
            transport / "valid_scores.csv",
            transport / "trajectories_valid_consensus_transport_fixed.jsonl",
            transport / "valid_minimal_cores.jsonl",
            nodes,
            features,
            probability,
            prior_boundary,
        ),
        transport / "trajectories_valid_consensus_transport_fixed.jsonl",
        transport / "valid_minimal_cores.jsonl",
    )
    valid = attach_time_steps(valid, Path(args.stage3_features), nodes)
    test = augment_data(
        load_split(
            transport / "test_scores.csv",
            transport / "trajectories_consensus_transport_fixed.jsonl",
            transport / "minimal_cores.jsonl",
            nodes,
            features,
            probability,
            prior_boundary,
        ),
        transport / "trajectories_consensus_transport_fixed.jsonl",
        transport / "minimal_cores.jsonl",
    )
    test = attach_time_steps(test, Path(args.stage3_features), nodes)
    observed_times = (
        valid["time_step"]
        if args.adaptation_mode == "inductive"
        else np.concatenate([valid["time_step"], test["time_step"]])
    )
    nonzero_times = observed_times[np.abs(observed_times) > EPS]
    if len(nonzero_times):
        time_min = float(np.min(nonzero_times))
        time_max = float(np.max(nonzero_times))
        valid_end = float(np.max(valid["time_step"]))
        span = max(time_max - time_min, 1.0)
        for frame in (valid, test):
            frame["time_norm"] = (frame["time_step"] - time_min) / span
            frame["time_gap"] = np.maximum(frame["time_step"] - valid_end, 0.0) / span
    else:
        for frame in (valid, test):
            frame["time_norm"] = np.zeros(len(frame["y"]), dtype=np.float64)
            frame["time_gap"] = np.zeros(len(frame["y"]), dtype=np.float64)
    valid_rank_core = np.zeros((len(valid["y"]), 8), dtype=np.float32)
    test_rank_core = np.zeros((len(test["y"]), 8), dtype=np.float32)
    # Reuse the established local boundary context, while the new controller
    # consumes the explicitly aligned core/non-core residuals above.
    from evicore.transfer.rank_anchored_counterfactual_head import rank_core_context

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
    boundary = topk_boundary_logit(valid)
    test_boundary = topk_boundary_logit(test)
    valid_matrices_all = make_matrices(valid, valid_rank_core, boundary)
    test_matrices_all = make_matrices(test, test_rank_core, test_boundary)
    valid_query = valid["queried"]
    test_query = test["queried"]
    valid_y = valid["y"][valid_query]
    core_gain_full = pairwise_boundary_gain(
        valid["y"],
        valid["base_logit"],
        valid["core_logit"],
        boundary,
        valid_query,
    )
    noncore_gain_full = pairwise_boundary_gain(
        valid["y"],
        valid["core_logit"],
        valid["full_logit"],
        boundary,
        valid_query,
        seed=31,
    )
    core_gain = core_gain_full[valid_query]
    noncore_gain = noncore_gain_full[valid_query]
    core_density = np.clip(
        core_gain / (np.abs(valid["core_residual"][valid_query]) + 0.25), -1.0, 1.0
    )
    noncore_density = np.clip(
        noncore_gain / (np.abs(valid["noncore_residual"][valid_query]) + 0.25),
        -1.0,
        1.0,
    )
    if args.adaptation_mode == "inductive":
        estimated_density_weights = np.ones(len(valid_y), dtype=np.float64)
        domain_diagnostics = {"domain_auc": 0.5, "mean_ratio": 1.0}
    else:
        estimated_density_weights, domain_diagnostics = temporal_density_weights(
            valid, test, args.seed
        )
    estimated_drift_strength = float(
        np.clip((domain_diagnostics["domain_auc"] - 0.55) / 0.40, 0.0, 1.0)
    )
    if args.adaptation_mode == "inductive":
        density_weights = np.ones_like(estimated_density_weights)
        drift_strength = 0.0
    elif args.adaptation_mode == "no_density":
        density_weights = np.ones_like(estimated_density_weights)
        drift_strength = estimated_drift_strength
    else:
        density_weights = estimated_density_weights
        drift_strength = estimated_drift_strength
    transport_scale = float(1.0 - 0.50 * drift_strength)
    weights = regression_weights(valid_y, core_gain, valid["base_logit"][valid_query] - boundary)
    weights *= density_weights
    weights /= max(float(np.mean(weights)), EPS)
    valid_matrices = {name: matrix[valid_query] for name, matrix in valid_matrices_all.items()}
    test_matrices = {name: matrix[test_query] for name, matrix in test_matrices_all.items()}
    oof, _ = fit_oof_regressors(
        valid_matrices,
        valid_y,
        core_density,
        noncore_density,
        weights,
        args.seed,
    )
    oof_core = combine_predictions(oof["core"])
    oof_noncore = combine_predictions(oof["noncore"])
    boundary_scale = max(
        0.05,
        float(np.median(np.abs(valid["core_residual"][valid_query]))),
        float(np.median(np.abs(valid["noncore_residual"][valid_query]))),
    )
    candidates = candidate_parameters(oof_core, oof_noncore, boundary_scale)
    core_coverage = float(np.mean(valid["core_available"][valid_query]))
    # Replace the v5 hard switch with continuous coverage trust.  The floor
    # keeps sparse domains conservative while still allowing high-quality
    # cores to contribute when their coverage is below 40%.
    core_trust = float(np.clip((core_coverage - 0.10) / 0.35, 0.15, 1.0))
    for candidate in candidates:
        candidate["core_trust"] = core_trust
        candidate["transport_scale"] = transport_scale
    best: tuple[float, dict[str, float], dict[str, float], dict[str, np.ndarray]] | None = None
    candidate_records: list[tuple[float, dict[str, float], dict[str, float], float]] = []
    valid_oof_core_full = np.zeros(len(valid["y"]), dtype=np.float64)
    valid_oof_noncore_full = np.zeros(len(valid["y"]), dtype=np.float64)
    valid_oof_core_full[valid_query] = oof_core
    valid_oof_noncore_full[valid_query] = oof_noncore
    base_valid = evaluate(valid["y"], valid["base_probability"])
    for params in candidates:
        score, details = apply_controller(
            valid,
            valid_oof_core_full,
            valid_oof_noncore_full,
            params,
            boundary,
        )
        metrics = evaluate(valid["y"], score)
        moves = net_boundary_moves(valid["y"], valid["base_probability"], score)
        core_used = float(np.mean(details["core_alpha"][valid_query] > 0.5))
        objective = (
            2.0 * metrics["ap"]
            + 1.2 * metrics["f1_at_1pct"]
            + 0.55 * metrics["recall_at_1pct"]
            + 0.05 * metrics["roc_auc"]
            + 0.0005 * moves["net_correct"]
            + 0.01 * core_used
        )
        objective -= 4.0 * max(0.0, float(base_valid["ap"]) - float(metrics["ap"]))
        row = (objective, params, metrics, details)
        candidate_records.append((objective, dict(params), dict(metrics), core_used))
        if best is None or objective > best[0]:
            best = row
    assert best is not None
    params = best[1]
    models = fit_full_regressors(valid_matrices, core_density, noncore_density, weights, args.seed)
    test_core_predictions = {}
    test_noncore_predictions = {}
    for name, matrix in test_matrices.items():
        core_model, noncore_model = models[name]
        test_core_predictions[name] = core_model.predict(matrix)
        test_noncore_predictions[name] = noncore_model.predict(matrix)
    test_core = np.zeros(len(test["y"]), dtype=np.float64)
    test_noncore = np.zeros(len(test["y"]), dtype=np.float64)
    test_core[test_query] = combine_predictions(test_core_predictions)
    test_noncore[test_query] = combine_predictions(test_noncore_predictions)
    fixed_score = sigmoid(test["base_logit"] + test["delta"])
    temporal_anchor_score = sigmoid(test["base_logit"] + transport_scale * test["delta"])
    # OOF validation score used by the independent threshold-calibration head.
    valid_oof_score, valid_oof_details = apply_controller(
        valid, valid_oof_core_full, valid_oof_noncore_full, params, boundary
    )
    valid_anchor_score = sigmoid(valid["base_logit"] + transport_scale * valid["delta"])
    final_score, details = apply_controller(test, test_core, test_noncore, params, test_boundary)
    core_only = dict(params)
    core_only["noncore_scale"] = 0.0
    core_only_score, core_only_details = apply_controller(
        test, test_core, test_noncore, core_only, test_boundary
    )
    no_core_details = dict(params)
    no_core_details["core_scale"] = 0.0
    no_core_details["core_trust"] = 0.0
    no_core_data = dict(test)
    no_core_data["core_residual"] = np.zeros_like(test["core_residual"])
    no_core_data["noncore_residual"] = test["delta"].copy()
    no_core_score, no_core_controller = apply_controller(
        no_core_data, test_core, test_noncore, no_core_details, test_boundary
    )
    # Under a severe covariate shift, the learned core response is not allowed
    # to overwrite the drift-calibrated anchor.  This is an unlabeled
    # abstention rule, not test-label selection.
    # Keep a small auditable core contribution even under severe drift; the
    # remaining mass stays on the unsupervised temporal anchor.
    drift_abstention_weight = float(np.clip(1.0 - drift_strength, 0.05, 1.0))
    raw_bcct_score = final_score.copy()
    final_score = (
        drift_abstention_weight * raw_bcct_score
        + (1.0 - drift_abstention_weight) * temporal_anchor_score
    )
    valid_final_score = (
        drift_abstention_weight * valid_oof_score
        + (1.0 - drift_abstention_weight) * valid_anchor_score
    )

    def select_candidate(
        predicate, criterion: str = "composite"
    ) -> tuple[float, dict[str, float], dict[str, float], float]:
        eligible = [row for row in candidate_records if predicate(row[1])]
        if not eligible:
            raise RuntimeError(f"No candidate is available for {criterion}")
        if criterion == "ap":
            return max(
                eligible,
                key=lambda row: (
                    float(row[2]["ap"]),
                    float(row[2]["f1_at_1pct"]),
                    float(row[0]),
                ),
            )
        if criterion == "f1_at_1pct":
            return max(
                eligible,
                key=lambda row: (
                    float(row[2]["f1_at_1pct"]),
                    float(row[2]["ap"]),
                    float(row[0]),
                ),
            )
        return max(eligible, key=lambda row: float(row[0]))

    ablation_specs = {
        "mandatory_composite": select_candidate(
            lambda value: value["core_gate_mode"] == "mandatory"
        ),
        "iterative_composite": select_candidate(
            lambda value: value["core_gate_mode"] == "iterative"
        ),
        "repair_focus_0": select_candidate(
            lambda value: abs(float(value["repair_focus"]) - 0.0) < 1e-9
        ),
        "repair_focus_065": select_candidate(
            lambda value: abs(float(value["repair_focus"]) - 0.65) < 1e-9
        ),
        "repair_focus_1": select_candidate(
            lambda value: abs(float(value["repair_focus"]) - 1.0) < 1e-9
        ),
        "ap_only_selection": select_candidate(lambda value: True, "ap"),
        "f1_at_1pct_only_selection": select_candidate(lambda value: True, "f1_at_1pct"),
    }
    ablation_results: dict[str, object] = {}
    ablation_score_arrays: dict[str, np.ndarray] = {}
    for name, record in ablation_specs.items():
        raw_score, ablation_details = apply_controller(
            test, test_core, test_noncore, record[1], test_boundary
        )
        blended_score = (
            drift_abstention_weight * raw_score
            + (1.0 - drift_abstention_weight) * temporal_anchor_score
        )
        ablation_results[name] = {
            "selection_criterion": (
                "ap"
                if name == "ap_only_selection"
                else "f1_at_1pct"
                if name == "f1_at_1pct_only_selection"
                else "composite"
            ),
            "selected_objective": float(record[0]),
            "selected_parameters": record[1],
            "validation_metrics": record[2],
            "test_raw": evaluate(test["y"], raw_score),
            "test": evaluate(test["y"], blended_score),
            "boundary_moves": net_boundary_moves(
                test["y"], test["base_probability"], blended_score
            ),
            "core_active_rate": float(np.mean(ablation_details["core_alpha"][test_query] > 0.5)),
            "noncore_active_rate": float(
                np.mean(ablation_details["noncore_alpha"][test_query] > 0.10)
            ),
        }
        ablation_score_arrays[name] = blended_score.astype(np.float32)
    fallback_used = False
    result = {
        "protocol": {
            "name": "Temporal-Adaptive Boundary-Contribution Core Transport",
            "acronym": "TA-BCCT",
            "paper_fallback": experiment.get("config", {})
            .get("core", {})
            .get("paper_fallback", False),
            "core_is_residual_carrier": True,
            "core_contribution_target": "boundary_loss_gain_density",
            "noncore_is_incremental_repair": True,
            "iterative_core_certificate": True,
            "temporal_density_reweighting": args.adaptation_mode == "transductive",
            "unlabeled_test_covariate_adaptation": args.adaptation_mode != "inductive",
            "adaptation_mode": args.adaptation_mode,
            "boundary_safe_transport": True,
            "low_coverage_policy": "continuous_core_trust",
            "validation_oof_folds": 5,
            "test_labels_used_for_selection": False,
        },
        "data": {
            "valid_queries": int(np.sum(valid_query)),
            "test_queries": int(np.sum(test_query)),
            "valid_core_available_rate": float(np.mean(valid["core_available"][valid_query])),
            "test_core_available_rate": float(np.mean(test["core_available"][test_query])),
            "valid_time_min": float(np.min(valid["time_step"])),
            "valid_time_max": float(np.max(valid["time_step"])),
            "test_time_min": float(np.min(test["time_step"])),
            "test_time_max": float(np.max(test["time_step"])),
        },
        "selection": {
            "selected_objective": float(best[0]),
            "selected_parameters": params,
            "validation_metrics": best[2],
            "validation_net_boundary_moves": net_boundary_moves(
                valid["y"],
                valid["base_probability"],
                apply_controller(
                    valid, valid_oof_core_full, valid_oof_noncore_full, params, boundary
                )[0],
            ),
            "validation_core_used_rate": float(np.mean(best[3]["core_alpha"][valid_query] > 0.5)),
            "oof_final_metrics": evaluate(valid["y"], valid_final_score),
            "core_trust": core_trust,
            "validation_boundary": boundary,
            "test_boundary": test_boundary,
        },
        "test": {
            "frozen_backbone": evaluate(test["y"], test["base_probability"]),
            "fixed_transport": evaluate(test["y"], fixed_score),
            "temporal_anchor": evaluate(test["y"], temporal_anchor_score),
            "core_only": evaluate(test["y"], core_only_score),
            "no_core_ablation": evaluate(test["y"], no_core_score),
            "bcct_raw": evaluate(test["y"], raw_bcct_score),
            "bcct": evaluate(test["y"], final_score),
            "low_coverage_fallback_used": fallback_used,
            "drift_abstention_weight": drift_abstention_weight,
            "boundary_moves": {
                "core_only": net_boundary_moves(
                    test["y"], test["base_probability"], core_only_score
                ),
                "no_core_ablation": net_boundary_moves(
                    test["y"], test["base_probability"], no_core_score
                ),
                "bcct_raw": net_boundary_moves(test["y"], test["base_probability"], raw_bcct_score),
                "bcct": net_boundary_moves(test["y"], test["base_probability"], final_score),
            },
            "core_active_rate": float(np.mean(details["core_alpha"][test_query] > 0.5)),
            "noncore_active_rate": float(np.mean(details["noncore_alpha"][test_query] > 0.10)),
        },
        "ablation_matrix": ablation_results,
        "diagnostics": {
            "valid_core_gain_mean": float(np.mean(core_gain)),
            "valid_noncore_gain_mean": float(np.mean(noncore_gain)),
            "valid_core_positive_gain_rate": float(np.mean(core_gain > 0.0)),
            "valid_noncore_positive_gain_rate": float(np.mean(noncore_gain > 0.0)),
            "boundary_scale": boundary_scale,
            "temporal_domain_auc": domain_diagnostics["domain_auc"],
            "temporal_mean_density_ratio": domain_diagnostics["mean_ratio"],
            "estimated_temporal_drift_strength": estimated_drift_strength,
            "temporal_drift_strength": drift_strength,
            "temporal_transport_scale": transport_scale,
            "valid_iterative_core_quality_mean": float(
                np.mean(iterative_core_quality(valid)[valid_query])
            ),
            "test_iterative_core_quality_mean": float(
                np.mean(iterative_core_quality(test)[test_query])
            ),
        },
    }
    (output / "bcct_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        output / "bcct_test_scores.npz",
        node_id=test["node"],
        y=test["y"],
        base=test["base_probability"].astype(np.float32),
        fixed_transport=fixed_score.astype(np.float32),
        core_only=core_only_score.astype(np.float32),
        no_core=no_core_score.astype(np.float32),
        temporal_anchor=temporal_anchor_score.astype(np.float32),
        bcct_raw=raw_bcct_score.astype(np.float32),
        bcct=final_score.astype(np.float32),
        core_residual=test["core_residual"].astype(np.float32),
        noncore_residual=test["noncore_residual"].astype(np.float32),
        core_alpha=details["core_alpha"].astype(np.float32),
        noncore_alpha=details["noncore_alpha"].astype(np.float32),
        safe_delta=details["safe_delta"].astype(np.float32),
        time_step=test["time_step"].astype(np.float32),
        core_quality=details["core_quality"].astype(np.float32),
        valid_node_id=valid["node"],
        valid_y=valid["y"],
        valid_base=valid["base_probability"].astype(np.float32),
        valid_fixed_transport=sigmoid(valid["base_logit"] + valid["delta"]).astype(np.float32),
        valid_temporal_anchor=valid_anchor_score.astype(np.float32),
        valid_bcct=valid_final_score.astype(np.float32),
        valid_time_step=valid["time_step"].astype(np.float32),
        **{f"ablation_{name}": values for name, values in ablation_score_arrays.items()},
    )
    joblib.dump(models, output / "bcct_models.joblib", compress=3)
    return result


def main() -> None:
    args = parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
