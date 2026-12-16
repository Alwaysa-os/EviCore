"""T-Finance data adapter; reuse EviCore without doubling an already symmetric graph."""

from pathlib import Path

import numpy as np

from evicore.data import Action, GraphData, GraphIndex
from evicore.representation import EvidenceFeatureBuilder


class FinanceData(GraphData):
    @classmethod
    def load(cls, data_path, stage2_path=None):
        with np.load(data_path, allow_pickle=False) as raw:
            x, y = raw["x"].copy(), raw["y"].copy()
            masks = {k: raw[k].copy() for k in ("train_mask", "valid_mask", "test_mask")}
        assert np.all(sum(m.astype(int) for m in masks.values()) <= 1)
        assert np.isfinite(x).all() and np.isin(y, [0, 1]).all()
        edge_index = np.load(Path(data_path).parent / "edge_index.npy", mmap_mode="r")
        e = edge_index.shape[1]
        return cls(
            x=x,
            y=y,
            edge_index=edge_index,
            **masks,
            edge_type=np.broadcast_to(np.int8(0), (e,)),
            edge_timestamp=np.broadcast_to(np.float32(0), (e,)),
            node_timestamp=np.zeros(len(y), dtype=np.float32),
            source_path=str(data_path),
        )


class FinanceIndex(GraphIndex):
    def __init__(self, data):
        self.indptr = np.load(Path(data.source_path).parent / "indptr.npy", mmap_mode="r")
        self.neighbor = np.load(Path(data.source_path).parent / "neighbors.npy", mmap_mode="r")
        degree = np.diff(self.indptr)
        self.out_degree = degree
        self.in_degree = degree
        self.total_degree = degree

    def actions_from(self, node, hop):
        lo, hi = self.indptr[node : node + 2]
        return [
            Action(int(i), int(node), int(self.neighbor[i]), int(i), 0, hop)
            for i in range(int(lo), int(hi))
        ]

    def candidate_actions(self, frontier_depth, visited_nodes, used_actions, max_candidates, rng):
        # Filter and sample array indices before constructing Python Action objects.
        # The full adjacency is retained; this is the existing uniform candidate cap.
        ids, sources, hops = [], [], []
        visited = np.fromiter(visited_nodes, dtype=np.int64)
        used = np.fromiter(used_actions, dtype=np.int64)
        for source, depth in frontier_depth.items():
            lo, hi = self.indptr[source : source + 2]
            eligible = np.arange(lo, hi, dtype=np.int64)
            keep = ~np.isin(self.neighbor[lo:hi], visited)
            if len(used):
                keep &= ~np.isin(eligible, used)
            eligible = eligible[keep]
            ids.append(eligible)
            sources.append(np.full(len(eligible), source, dtype=np.int32))
            hops.append(np.full(len(eligible), depth + 1, dtype=np.int32))
        if not ids:
            return []
        ids, sources, hops = map(np.concatenate, (ids, sources, hops))
        take = (
            rng.choice(len(ids), max_candidates, replace=False)
            if len(ids) > max_candidates
            else np.arange(len(ids))
        )
        return [
            Action(
                int(ids[j]),
                int(sources[j]),
                int(self.neighbor[ids[j]]),
                int(ids[j]),
                0,
                int(hops[j]),
            )
            for j in take
        ]


class FinanceFeatures(EvidenceFeatureBuilder):
    def descriptor(self, query, action):
        result = super().descriptor(query, action)
        # Undirected similarity relations carry neither payment-flow direction nor time.
        result[:2] = 0
        return result


def install():
    import evicore.experiment as experiment

    experiment.GraphData = FinanceData
    experiment.GraphIndex = FinanceIndex
    experiment.EvidenceFeatureBuilder = FinanceFeatures
    return experiment


def check(path):
    data = FinanceData.load(path)
    graph = FinanceIndex(data)
    # Compare optimized sampling against inherited exhaustive candidate enumeration.
    for node in [0, 100, 1000, 10000]:
        state = {node: 0}
        neighbor = int(graph.neighbor[graph.indptr[node]])
        state[neighbor] = 1
        for cap in [1, 32, 48, 100000]:
            actual = graph.candidate_actions(
                state, {node, neighbor}, set(), cap, np.random.default_rng(42)
            )
            expected = GraphIndex.candidate_actions(
                graph, state, {node, neighbor}, set(), cap, np.random.default_rng(42)
            )
            assert actual == expected
    altered = data.y.copy()
    altered[data.test_mask] = 1 - altered[data.test_mask]
    features = FinanceFeatures(data, graph)
    action = graph.actions_from(0, 1)[0]
    before = features.observe(0, action).copy()
    data.y = altered
    np.testing.assert_array_equal(before, features.observe(0, action))
    assert np.all(features.descriptor(0, action)[:2] == 0)
    print(
        "PASS: exact candidate sampling; held-out labels absent from evidence features", flush=True
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nodes", type=Path)
    check(parser.parse_args().nodes)
