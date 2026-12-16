"""Evaluate genuine score files and optionally rerun the frozen controller from trusted local artifacts."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def corrected_row(c, t):
    assert c["query"] == t["query"] and c["full_size"] == len(t["ledger"])
    if c["sufficient"]:
        return dict(c, paper_fallback=True)
    return dict(
        c,
        paper_fallback=True,
        core_indices=[],
        noncore_indices=list(range(c["full_size"])),
        core_size=0,
        core_logit=t["prior_logit"],
        without_core_logit=c["full_logit"],
        core_removal_delta=0.0,
        noncore_removal_delta=abs(c["full_logit"] - t["prior_logit"]),
    )


def evaluate(a):
    y, ids = a["y"], a["node_id"]
    assert y.ndim == 1 and len(ids) == len(y) == len(np.unique(ids)) and set(y) == {0, 1}
    k = (len(y) + 99) // 100
    out = {}
    for key in ("base", "no_core", "core_only", "bcct"):
        p = a[key]
        assert p.shape == y.shape and np.isfinite(p).all()
        order = np.lexsort((ids, -p))
        out[key] = {
            "ap": float(average_precision_score(y, p)),
            "auc": float(roc_auc_score(y, p)),
            "p_at_1pct": float(y[order[:k]].mean()),
        }
    return out


def replay(r, controller, dataset, seed, a):
    import joblib

    from evicore.transfer import temporal_adaptive_bcct_matrix as tr
    from evicore.transfer.rank_anchored_counterfactual_head import rank_core_context
    from evicore.transfer.three_classifier_heads import read_jsonl

    up = r / "upstream"
    anchor = r / "anchor"
    feat = anchor / "anchor_features.npz"
    key = "features" if dataset == "dgraphfin" else "x"
    nodes, x, p = tr.load_stage3_artifacts(feat, anchor / "anchor_scores.npz", key)
    pb = json.loads((up / "experiment_results.json").read_text(encoding="utf8"))["prior"][
        "boundary_logit"
    ]
    params = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / dataset / "selected.json").read_text()
    )[str(seed)]
    mode = params.pop("adaptation_mode")
    models = joblib.load(controller / "bcct_models.joblib")
    traj = up / "trajectories_consensus_transport_fixed.jsonl"
    source = up / "minimal_cores.jsonl"
    records, cores = read_jsonl(traj), read_jsonl(source)
    assert cores.keys() == records.keys()
    valid_time = a["valid_time_step"].astype(float)

    def score(path, fix):
        f = tr.load_split(up / "test_scores.csv", traj, path, nodes, x, p, pb)
        np.testing.assert_array_equal(f["node"], a["node_id"])
        np.testing.assert_array_equal(f["base_probability"], a["base"])
        f["y"] = np.zeros_like(f["y"])
        f = tr.attach_time_steps(tr.augment_data(f, traj, path), feat, nodes)
        if fix:
            np.testing.assert_array_equal(f["core_available"], f["core_sufficient"])
            assert not np.any(f["core_residual"][f["core_sufficient"] == 0])
        np.testing.assert_allclose(
            f["core_residual"] + f["noncore_residual"], f["delta"], atol=1e-12, rtol=0
        )
        times = valid_time if mode == "inductive" else np.r_[valid_time, f["time_step"]]
        times = times[np.abs(times) > 1e-8]
        span = max(float(np.ptp(times)), 1.0) if len(times) else 1.0
        f["time_norm"] = (
            (f["time_step"] - times.min()) / span if len(times) else np.zeros(len(f["node"]))
        )
        f["time_gap"] = (
            np.maximum(f["time_step"] - valid_time.max(), 0.0) / span
            if len(times)
            else np.zeros(len(f["node"]))
        )
        b = tr.topk_boundary_logit(f)
        matrices = tr.make_matrices(f, rank_core_context(f, traj, path), b)
        q = f["queried"]
        predictions = []
        for i in (0, 1):
            y = np.zeros(len(q))
            y[q] = tr.combine_predictions(
                {k: pair[i].predict(matrices[k][q], num_threads=2) for k, pair in models.items()}
            )
            predictions.append(y)
        result = {}
        for name in ("bcct", "core_only", "no_core"):
            settings = dict(params)
            data = dict(f)
            if name == "core_only":
                settings["noncore_scale"] = 0.0
            if name == "no_core":
                settings.update(core_scale=0.0, core_trust=0.0)
                data.update(core_residual=np.zeros(len(q)), noncore_residual=f["delta"])
            value, details = tr.apply_controller(data, *predictions, settings, b)
            if fix:
                assert not np.any(details["core_delta"][f["core_sufficient"] == 0])
            result[name] = value.astype("f")
        return result

    hist = score(source, False)
    result = {}
    for name, pred in hist.items():
        result[name + "_max_error"] = float(abs(pred - a[name]).max())
        result[name + "_replayed_ap"] = float(average_precision_score(a["y"], pred))
    with tempfile.TemporaryDirectory() as tmp:
        corrected = Path(tmp) / "cores.jsonl"
        with corrected.open("w", encoding="utf8") as stream:
            for q, c in cores.items():
                print(json.dumps(corrected_row(c, records[q])), file=stream)
        revised = score(corrected, True)
        for name, pred in revised.items():
            result[name + "_fallback_ap"] = float(average_precision_score(a["y"], pred))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks are enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["dgraphfin", "elliptic", "tfinance"])
    parser.add_argument("seed", type=int, choices=range(42, 47))
    parser.add_argument("scores", type=Path, help="For T-Finance use the unmasked final_scores.npz")
    parser.add_argument("--run", type=Path, help="Trusted directory containing anchor and upstream")
    parser.add_argument(
        "--controller", type=Path, help="Trusted directory with the original fitted joblib models"
    )
    args = parser.parse_args()
    if bool(args.run) != bool(args.controller):
        parser.error("Supply both directories for model replay.")
    with np.load(args.scores, allow_pickle=False) as scores:
        a = dict(scores)
    expected = {"dgraphfin": (183840, 2326), "elliptic": (16670, 1083), "tfinance": (15823, 725)}
    if (len(a["y"]), sum(a["y"])) != expected[args.dataset]:
        parser.error("Unexpected population or masked labels.")
    result = evaluate(a)
    if args.run:
        result["replay"] = replay(args.run, args.controller, args.dataset, args.seed, a)
    print(json.dumps(result, indent=2))
