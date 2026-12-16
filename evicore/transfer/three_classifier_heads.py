from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z), -30.0, 30.0)))


def evaluate(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    k = max(1, int(np.ceil(len(y) * 0.01)))
    order = np.argsort(-p, kind="stable")[:k]
    tp = int(np.sum(y[order] == 1))
    positives = max(1, int(np.sum(y == 1)))
    precision = tp / k
    recall = tp / positives
    threshold = p >= 0.5
    threshold_tp = int(np.sum(threshold & (y == 1)))
    threshold_precision = threshold_tp / max(1, int(np.sum(threshold)))
    threshold_recall = threshold_tp / positives
    return {
        "n": int(len(y)),
        "positives": int(np.sum(y == 1)),
        "roc_auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "precision_at_1pct": float(precision),
        "recall_at_1pct": float(recall),
        "f1_at_1pct": float(2 * precision * recall / max(EPS, precision + recall)),
        "precision_at_0.5": float(threshold_precision),
        "recall_at_0.5": float(threshold_recall),
        "f1_at_0.5": float(
            2
            * threshold_precision
            * threshold_recall
            / max(EPS, threshold_precision + threshold_recall)
        ),
    }


def read_jsonl(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[int(row["query"])] = row
    return rows


def trajectory_features(row: dict | None, core: dict | None) -> np.ndarray:
    if row is None:
        return np.zeros(14, dtype=np.float64)
    ledger = row.get("ledger", [])
    increments = np.asarray(
        [float(step.get("evidence_increment", 0.0)) for step in ledger],
        dtype=np.float64,
    )
    redundancies = np.asarray(
        [float(step.get("redundancy", 0.0)) for step in ledger], dtype=np.float64
    )
    entropy = np.asarray(
        [float(step.get("entropy_reduction", 0.0)) for step in ledger],
        dtype=np.float64,
    )
    signs = np.sign(increments)
    final_delta = float(row.get("final_logit", row.get("prior_logit", 0.0))) - float(
        row.get("prior_logit", 0.0)
    )
    core = core or {}
    full_size = max(1.0, float(core.get("full_size", len(ledger))))
    core_size = float(core.get("core_size", 0.0))
    core_removal = abs(float(core.get("core_removal_delta", 0.0)))
    return np.asarray(
        [
            1.0,
            float(len(ledger)),
            final_delta,
            abs(final_delta),
            float(np.sum(increments)) if len(increments) else 0.0,
            float(np.max(np.abs(increments))) if len(increments) else 0.0,
            float(np.mean(np.abs(increments))) if len(increments) else 0.0,
            float(np.mean(signs == np.sign(final_delta)))
            if len(increments) and final_delta != 0
            else 0.0,
            float(row.get("last_state_fraud_belief", 0.5)) - 0.5,
            float(np.mean(redundancies)) if len(redundancies) else 0.0,
            float(np.mean(entropy)) if len(entropy) else 0.0,
            float(core.get("sufficient", False)),
            core_size / full_size,
            core_removal,
        ],
        dtype=np.float64,
    )


def load_split(
    csv_path: Path,
    stage3: dict[int, float],
    trajectories: dict[int, dict],
    cores: dict[int, dict],
    boundary: float,
) -> dict[str, np.ndarray]:
    frame = pd.read_csv(csv_path)
    node = frame["node_id"].to_numpy(np.int64)
    base_probability = np.asarray([stage3[int(value)] for value in node], dtype=np.float64)
    prior_probability = frame["prior"].to_numpy(np.float64)
    transport_probability = frame["consensus_transport_fixed"].to_numpy(np.float64)
    delta = logit(transport_probability) - logit(prior_probability)
    nav = np.vstack(
        [trajectory_features(trajectories.get(int(n)), cores.get(int(n))) for n in node]
    )
    base_logit = logit(base_probability)
    distance = np.abs(base_logit - boundary)
    return {
        "node": node,
        "y": frame["label"].to_numpy(np.int64),
        "base_probability": base_probability,
        "base_logit": base_logit,
        "prior_probability": prior_probability,
        "transport_probability": transport_probability,
        "delta": delta,
        "nav": nav,
        "boundary_distance": distance,
    }


def apply_residual(
    data: dict[str, np.ndarray], up: float, down: float, gate: np.ndarray | None = None
) -> np.ndarray:
    delta = data["delta"]
    coefficient = np.where(delta >= 0.0, float(up), float(down))
    if gate is not None:
        coefficient = coefficient * np.asarray(gate, dtype=np.float64)
    return sigmoid(data["base_logit"] + coefficient * delta)


def objective(y: np.ndarray, p: np.ndarray) -> float:
    result = evaluate(y, p)
    return float(result["ap"] + 0.5 * result["f1_at_1pct"])


def fit_residual_conservation(valid: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    grid = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
    queried = np.abs(valid["delta"]) > 1e-10
    best = None
    for up in grid:
        for down in grid:
            p = apply_residual(valid, up, down)
            query_objective = objective(valid["y"][queried], p[queried])
            global_objective = objective(valid["y"], p)
            score = 0.75 * query_objective + 0.25 * global_objective
            if best is None or score > best[0]:
                best = (
                    score,
                    up,
                    down,
                    evaluate(valid["y"], p),
                    evaluate(valid["y"][queried], p[queried]),
                )
    assert best is not None
    _, up, down, valid_metrics, query_metrics = best
    return {
        "name": "residual_conservation_head",
        "selected_up_scale": up,
        "selected_down_scale": down,
        "validation_objective": best[0],
        "validation_metrics": valid_metrics,
        "validation_queried_metrics": query_metrics,
        "validation_queried_rows": int(np.sum(queried)),
    }, apply_residual(valid, up, down)


def gate_matrix(data: dict[str, np.ndarray], boundary: float) -> np.ndarray:
    nav = data["nav"]
    base_margin = data["base_logit"] - boundary
    delta = data["delta"]
    return np.column_stack(
        [
            base_margin,
            np.abs(base_margin),
            delta,
            np.abs(delta),
            nav[:, 1],
            nav[:, 7],
            np.abs(nav[:, 8]),
            nav[:, 9],
            nav[:, 11],
            nav[:, 12],
            nav[:, 13],
        ]
    ).astype(np.float32)


def fit_counterfactual_gate(
    valid: dict[str, np.ndarray], test: dict[str, np.ndarray], boundary: float
) -> tuple[dict, np.ndarray]:
    queried = np.abs(valid["delta"]) > 1e-10
    base_p = sigmoid(valid["base_logit"])
    full_p = apply_residual(valid, 1.0, 1.0)
    base_loss = -(
        valid["y"] * np.log(np.clip(base_p, EPS, 1 - EPS))
        + (1 - valid["y"]) * np.log(np.clip(1 - base_p, EPS, 1 - EPS))
    )
    full_loss = -(
        valid["y"] * np.log(np.clip(full_p, EPS, 1 - EPS))
        + (1 - valid["y"]) * np.log(np.clip(1 - full_p, EPS, 1 - EPS))
    )
    take = queried & np.isfinite(base_loss) & np.isfinite(full_loss)
    target = (base_loss[take] > full_loss[take]).astype(np.int64)
    matrix = gate_matrix(valid, boundary)[take]
    if len(np.unique(target)) < 2:
        raise RuntimeError("Validation gate target has only one class")
    counts = np.bincount(target, minlength=2).astype(np.float64)
    weights = np.asarray([1.0 / max(counts[int(label)], 1.0) for label in target])
    model = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=60,
        l2_regularization=0.2,
        random_state=42,
    )
    model.fit(matrix, target, sample_weight=weights)
    valid_gate = np.zeros(len(valid["y"]), dtype=np.float64)
    valid_gate[take] = model.predict_proba(gate_matrix(valid, boundary)[take])[:, 1]
    test_gate = model.predict_proba(gate_matrix(test, boundary))[:, 1]
    prediction = apply_residual(test, 1.0, 1.0, test_gate)
    valid_prediction = apply_residual(valid, 1.0, 1.0, valid_gate)
    return {
        "name": "counterfactual_sufficiency_gate",
        "training_rows": int(np.sum(take)),
        "positive_improvement_fraction": float(np.mean(target)),
        "validation_metrics": evaluate(valid["y"], valid_prediction),
        "validation_gate_mean": float(np.mean(valid_gate[take])),
        "test_gate_mean_queried": float(np.mean(test_gate[np.abs(test["delta"]) > 1e-10])),
    }, prediction


def fit_alert_boundary_ranker(
    valid: dict[str, np.ndarray], test: dict[str, np.ndarray], boundary: float
) -> tuple[dict, np.ndarray]:
    bands = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
    scales = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
    best = None
    for band in bands:
        gate = np.exp(-valid["boundary_distance"] / band)
        for up in scales:
            for down in scales:
                p = apply_residual(valid, up, down, gate)
                score = objective(valid["y"], p)
                if best is None or score > best[0]:
                    best = (score, band, up, down, evaluate(valid["y"], p))
    assert best is not None
    _, band, up, down, valid_metrics = best
    test_gate = np.exp(-test["boundary_distance"] / band)
    return {
        "name": "alert_boundary_transport_ranker",
        "selected_boundary_band": band,
        "selected_up_scale": up,
        "selected_down_scale": down,
        "validation_objective": best[0],
        "validation_metrics": valid_metrics,
    }, apply_residual(test, up, down, test_gate)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage3-scores", required=True)
    parser.add_argument("--transport-dir", required=True)
    parser.add_argument("--experiment-results", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.transport_dir)
    results = json.loads(Path(args.experiment_results).read_text(encoding="utf-8"))
    boundary = float(results["prior"]["boundary_logit"])
    raw = np.load(args.stage3_scores)
    stage3_map = dict(
        zip(
            raw["node_ids"].astype(np.int64).tolist(),
            raw["stage3_probability"].astype(np.float64).tolist(),
        )
    )
    valid_traj = read_jsonl(root / "trajectories_valid_consensus_transport_fixed.jsonl")
    test_traj = read_jsonl(root / "trajectories_consensus_transport_fixed.jsonl")
    valid_cores = read_jsonl(root / "valid_minimal_cores.jsonl")
    test_cores = read_jsonl(root / "minimal_cores.jsonl")
    valid = load_split(root / "valid_scores.csv", stage3_map, valid_traj, valid_cores, boundary)
    test = load_split(root / "test_scores.csv", stage3_map, test_traj, test_cores, boundary)

    model_results: dict[str, object] = {
        "protocol": {
            "validation_only_selection": True,
            "stage3_backbone_unchanged": True,
            "test_nodes": int(len(test["y"])),
            "valid_nodes": int(len(valid["y"])),
        },
        "baseline": {
            "legacy_stage3": evaluate(test["y"], test["base_probability"]),
            "transport_only": evaluate(test["y"], test["transport_probability"]),
        },
        "heads": {},
    }

    head_a, _ = fit_residual_conservation(valid)
    a_test = apply_residual(test, head_a["selected_up_scale"], head_a["selected_down_scale"])
    head_a["test_metrics"] = evaluate(test["y"], a_test)
    model_results["heads"][head_a["name"]] = head_a

    head_b, b_test = fit_counterfactual_gate(valid, test, boundary)
    head_b["test_metrics"] = evaluate(test["y"], b_test)
    model_results["heads"][head_b["name"]] = head_b

    head_c, c_test = fit_alert_boundary_ranker(valid, test, boundary)
    head_c["test_metrics"] = evaluate(test["y"], c_test)
    model_results["heads"][head_c["name"]] = head_c

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model_results, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        output.with_name("three_head_test_scores.npz"),
        node_id=test["node"],
        y=test["y"],
        stage3=test["base_probability"].astype(np.float32),
        transport=test["transport_probability"].astype(np.float32),
        residual_conservation=a_test.astype(np.float32),
        counterfactual_gate=b_test.astype(np.float32),
        alert_boundary_ranker=c_test.astype(np.float32),
    )
    print(json.dumps(model_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
