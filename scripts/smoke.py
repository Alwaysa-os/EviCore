"""Exercise the selected routing profile twice on a synthetic graph."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch

from evicore.config import ExperimentConfig
from evicore.transfer.three_classifier_heads import read_jsonl
from run import fit


def exercise(tmp, flip, routing):
    cfg = ExperimentConfig.from_json(
        Path(__file__).resolve().parents[1] / "configs/dgraphfin/42.json"
    )
    rng = np.random.default_rng(28)
    ids = np.arange(640)
    x = rng.normal(size=(len(ids), 10)).astype("f")
    edges = np.stack([np.tile(ids, 2), np.r_[(ids + 1) % len(ids), rng.permutation(ids)]])
    y = (x[:, 0] + x[:, 1] + rng.normal(size=len(ids)) > 1.4).astype(int)
    test = ids >= 480
    if flip:
        y[test] = 1 - y[test]
    anchor = tmp / "anchor.npz"
    np.savez(anchor, node_ids=ids, features=x, stage3_probability=1 / (1 + np.exp(-x[:, 0])))
    np.savez(
        tmp / "graph.npz",
        x=x,
        y=y,
        edge_index=edges,
        train_mask=ids < 320,
        valid_mask=(ids >= 320) & ~test,
        test_mask=test,
    )
    cfg.evaluation.external_query_scores = str(anchor)
    cfg.evaluation.query_node_limit = 100
    cfg.evaluation.valid_query_node_limit = 100
    cfg.prior.max_iter = 12
    cfg.prior.min_samples_leaf = 8
    cfg.evidence.epochs = 2
    cfg.evidence.max_train_queries = 144
    cfg.evidence.max_valid_queries = 72
    cfg.evidence.hidden_dim = 16
    # Isolate label dependence from CPU dropout variability in this synthetic test.
    cfg.evidence.dropout = 0.0
    cfg.evidence.rollout_steps = 3
    cfg.navigator.max_train_queries = 100
    cfg.navigator.states_per_query = 2
    cfg.navigator.actions_per_state = 4
    cfg.navigator.max_iter = 12
    cfg.navigator.min_samples_leaf = 6
    cfg.core.paper_fallback = routing == "paper"
    target = tmp / "example"
    result = fit(cfg, tmp / "graph.npz", anchor, anchor, target, "features", "inductive")
    assert result["routing"] == routing
    up = target / "upstream"
    selector = joblib.load(up / "selector.joblib")
    assert selector.builder is None and selector.prior_probability.size == 0
    assert selector.training_rows > 0 and hasattr(selector.model, "classes_")
    assert joblib.load(up / "prior.joblib").calibrator is not None
    for filename in ["valid_minimal_cores.jsonl", "minimal_cores.jsonl"]:
        cores = read_jsonl(up / filename)
        assert all(c["paper_fallback"] == cfg.core.paper_fallback for c in cores.values())
        if cfg.core.paper_fallback:
            assert all(c["sufficient"] or not c["core_indices"] for c in cores.values())
    ledger = read_jsonl(up / "trajectories_consensus_transport_fixed.jsonl")
    actions = {q: [s["action_id"] for s in t["ledger"]] for q, t in ledger.items()}
    assert len(actions) == 100 and all(0 < len(a) <= 2 for a in actions.values())
    out = target / "ta_bcct"
    with np.load(out / "bcct_test_scores.npz") as a:
        assert np.array_equal(a["y"], y[test]) and np.isfinite(a["bcct"]).all()
        assert np.any(a["base"] != a["bcct"])
        if not flip:
            print("Synthetic examples (ledger positions start at zero)")
            for name, select in (
                (
                    "Retained evidence",
                    lambda c: c["sufficient"] and c["evidence_required"] and c["core_size"],
                ),
                ("Sufficient prior", lambda c: c["sufficient"] and not c["core_size"]),
                ("Failed margin", lambda c: not c["sufficient"]),
            ):
                q = next((q for q, c in cores.items() if select(c)), None)
                if q is None:
                    continue
                i = np.flatnonzero(a["node_id"] == q).item()
                print(
                    f"{name:18}  query {q}  actions {actions[q]}  core {cores[q]['core_indices']}  "
                    f"anchor {a['base'][i]:.5f} -> final {a['bcct'][i]:.5f}"
                )
            if cfg.core.paper_fallback:
                failed = np.isin(a["node_id"], [q for q, c in cores.items() if not c["sufficient"]])
                assert np.all(a["core_residual"][failed] == 0)
        return actions, a["bcct"].copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing", choices=("paper", "archive"), default="paper")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so validation checks are enabled.")
    # Avoid repeating the same array/feature-name notice for each branch and fold.
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    )
    warnings.filterwarnings("once", message="The least populated class in y")
    torch.set_num_threads(1)
    results = []
    for flip in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            results.append(exercise(Path(tmp), flip, args.routing))
    changed = sum(results[1][0].get(k) != v for k, v in results[0][0].items())
    assert changed == 0, changed
    np.testing.assert_array_equal(results[0][1], results[1][1])
    print(
        f"PASS {args.routing} synthetic training, 100 queries, 160 ranked nodes. Flipping test labels preserved all actions and scores."
    )
