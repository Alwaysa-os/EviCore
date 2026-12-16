"""Fit EviCore from prepared graph and frozen anchor exports for one seed."""

import argparse
import json
from pathlib import Path

from evicore.config import ExperimentConfig
from evicore.experiment import ExperimentRunner
from evicore.transfer.temporal_adaptive_bcct_matrix import run as fit_transfer
from scripts.check_archive import evaluate


def fit(cfg, graph, features, scores, output, feature_key, adaptation):
    import numpy as np

    for path in (graph, features, scores):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See docs/data.md for the input layout.")
    output.mkdir(parents=True, exist_ok=False)
    cfg.evaluation.external_query_scores = str(scores)
    up = output / "upstream"
    ExperimentRunner(str(graph), str(up), cfg).run("all")
    transfer = output / "ta_bcct"
    fit_transfer(
        argparse.Namespace(
            stage3_features=features,
            stage3_scores=scores,
            feature_key=feature_key,
            base_score_key=cfg.evaluation.external_query_score_key,
            transport_dir=up,
            experiment_results=up / "experiment_results.json",
            output_dir=transfer,
            seed=cfg.evaluation.seed,
            adaptation_mode=adaptation,
        )
    )
    with np.load(transfer / "bcct_test_scores.npz", allow_pickle=False) as test:
        metrics = evaluate(test)
    summary = dict(
        seed=cfg.evaluation.seed,
        adaptation=adaptation,
        routing="paper" if cfg.core.paper_fallback else "archive",
        metrics=metrics,
    )
    (output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        parser.error("Run without -O so validation checks are enabled.")
    parser.add_argument("--dataset", required=True, choices=["dgraphfin", "elliptic", "tfinance"])
    parser.add_argument("--seed", type=int, required=True, choices=range(42, 47))
    parser.add_argument(
        "--routing",
        required=True,
        choices=["archive", "paper"],
        help="Historical routing or Algorithm 1 fallback for both splits",
    )
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    dataset = args.dataset
    directory = Path(__file__).resolve().parent / "configs" / dataset
    cfg = ExperimentConfig.from_json(directory / f"{args.seed}.json")
    if cfg.evaluation.seed != args.seed:
        parser.error("Configuration seed does not match the requested seed.")
    cfg.core.paper_fallback = args.routing == "paper"
    graph = args.inputs / dataset / "graph.npz"
    if dataset == "tfinance":
        from evicore import tfinance

        tfinance.install()
        graph = args.inputs / dataset / "prepared" / "nodes.npz"
    anchor = args.inputs / dataset / str(args.seed)
    target = args.output / args.routing / dataset / f"seed{args.seed}"
    if target.exists():
        parser.error(f"{target} already exists. Choose a new --output directory.")
    summary = fit(
        cfg,
        graph,
        anchor / "anchor_features.npz",
        anchor / "anchor_scores.npz",
        target,
        "features" if dataset == "dgraphfin" else "x",
        "transductive" if dataset == "dgraphfin" else "inductive",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
