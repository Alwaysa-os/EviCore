"""Check recorded actions and neural prefixes on trusted graph and model artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evicore.config import ExperimentConfig
from evicore.data import GraphData, GraphIndex
from evicore.evidence import EvidencePosteriorModel
from evicore.representation import EvidenceFeatureBuilder, TraversalState
from evicore.tfinance import FinanceData, FinanceFeatures, FinanceIndex
from evicore.transfer.three_classifier_heads import read_jsonl


def masked_graph(d, path):
    if d == "tfinance":
        data = FinanceData.load(path)
        graph = FinanceIndex(data)
    else:
        data = GraphData.load(path)
        graph = GraphIndex(data)
    data.y[data.test_mask] = -1
    return data, graph


def replay(d, s, data, graph, r, expected):
    up = r / "upstream"
    ev = up / "evidence_model.pt"
    assert hashlib.sha256(ev.read_bytes()).hexdigest() == expected
    model = EvidencePosteriorModel.load(str(ev), s)
    cfg = ExperimentConfig.from_json(
        Path(__file__).resolve().parents[1] / "configs" / d / f"{s}.json"
    )
    assert cfg.navigator.max_candidates == 48
    builder = (FinanceFeatures if d == "tfinance" else EvidenceFeatureBuilder)(
        data, graph, model.config.type_buckets, model.config.structure_relation_features
    )
    prior = np.load(up / "prior_outputs.npz")["posterior_logit"]
    logs = read_jsonl(up / "trajectories_consensus_transport_fixed.jsonl")
    batch = []
    errors = []

    def flush():
        ids, states, seq, ref = map(np.asarray, zip(*batch))
        pred = model.predict_batch(data.x[ids], states, prior[ids], seq)
        errors.extend(abs(pred - ref))
        batch.clear()

    count = miss = short = 0
    for q, t in logs.items():
        assert data.y[q] == -1 and data.test_mask[q] and abs(prior[q] - t["prior_logit"]) < 1e-6
        state = TraversalState.start(q)
        rng = np.random.default_rng(s + q * 1009)
        for k in t["ledger"]:
            choices = builder.candidates(state, 48, rng)
            assert len(choices) <= 48
            found = [a for a in choices if a.action_id == k["action_id"]]
            count += 1
            if len(found) != 1:
                miss += 1
                break
            a = found[0]
            assert all(
                getattr(a, key) == k[key]
                for key in ("neighbor", "source", "edge_id", "direction", "hop")
            )
            state.add(a, builder.observe(q, a))
            batch.append(
                (
                    q,
                    builder.summarize(state.observations),
                    builder.pad_sequence(state.observations, model.config.rollout_steps),
                    k["raw_posterior_after"],
                )
            )
            if len(batch) == 512:
                flush()
        else:
            if len(t["ledger"]) < 2:
                assert not builder.candidates(state, 48, rng)
                short += 1
    if batch:
        flush()
    err = np.array(errors)
    assert np.isfinite(err).all()
    return dict(
        dataset=d,
        seed=s,
        queries=len(logs),
        actions=count,
        missing=miss,
        exhausted=short,
        scored=len(err),
        max_abs_logit_error=err.max(),
        p99_abs_logit_error=np.quantile(err, 0.99),
        gt_1e_minus_5=int((err > 1e-5).sum()),
        gt_1e_minus_4=int((err > 1e-4).sum()),
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks are enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["dgraphfin", "elliptic", "tfinance"])
    parser.add_argument("seed", type=int, choices=range(42, 47))
    parser.add_argument("graph", type=Path)
    parser.add_argument("run", type=Path, help="Trusted directory containing upstream")
    parser.add_argument("sha256", help="Expected digest of the trusted evidence model")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data, graph = masked_graph(args.dataset, args.graph)
    stats = replay(args.dataset, args.seed, data, graph, args.run, args.sha256)
    print(json.dumps(stats, indent=2))
    assert not stats["missing"] and stats["scored"] == stats["actions"]
