from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


def _as_mask(value: np.ndarray, size: int) -> np.ndarray:
    value = np.asarray(value)
    if value.dtype == bool and value.shape == (size,):
        return value.copy()
    mask = np.zeros(size, dtype=bool)
    mask[value.astype(np.int64)] = True
    return mask


def _first_existing(root: Path, patterns: Iterable[str]) -> Optional[Path]:
    for pattern in patterns:
        direct = root / pattern
        if direct.exists():
            return direct
        matches = list(root.glob(f"**/{pattern}"))
        if matches:
            return matches[0]
    return None


@dataclass
class GraphData:
    x: np.ndarray
    y: np.ndarray
    edge_index: np.ndarray
    train_mask: np.ndarray
    valid_mask: np.ndarray
    test_mask: np.ndarray
    edge_type: np.ndarray
    edge_timestamp: np.ndarray
    node_timestamp: np.ndarray
    legacy_s1: Optional[np.ndarray] = None
    legacy_s2: Optional[np.ndarray] = None
    source_path: str = ""

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def labeled_mask(self) -> np.ndarray:
        return (self.y == 0) | (self.y == 1)

    @classmethod
    def load(cls, data_path: str | Path, stage2_path: str | Path | None = None) -> "GraphData":
        supplied = Path(data_path).expanduser().resolve()
        if supplied.is_dir():
            source = _first_existing(
                supplied,
                [
                    "dgraphfin_screening_nograph_staticfair.npz",
                    "dgraphfin_graph_arrays.npz",
                    "dgraphfin.npz",
                ],
            )
            if source is None:
                raise FileNotFoundError(f"No compatible DGraphFin npz found below {supplied}")
        else:
            source = supplied
        if not source.exists():
            raise FileNotFoundError(source)

        raw = np.load(source, allow_pickle=True)
        required = {"x", "y", "edge_index"}
        missing = required.difference(raw.files)
        if missing:
            raise KeyError(f"{source} is missing required arrays: {sorted(missing)}")

        x = np.asarray(raw["x"], dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        x = np.clip(x, -20.0, 20.0)
        y = np.asarray(raw["y"], dtype=np.int64).reshape(-1)
        edge_index = np.asarray(raw["edge_index"], dtype=np.int64)
        if edge_index.shape[0] != 2:
            edge_index = edge_index.T
        if edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {edge_index.shape}")

        n = x.shape[0]
        train_mask = _as_mask(raw["train_mask"], n) if "train_mask" in raw else np.zeros(n, bool)
        valid_mask = _as_mask(raw["valid_mask"], n) if "valid_mask" in raw else np.zeros(n, bool)
        test_mask = _as_mask(raw["test_mask"], n) if "test_mask" in raw else np.zeros(n, bool)
        if not train_mask.any():
            raise ValueError("A fixed train_mask is required for the static-fair protocol")

        e = edge_index.shape[1]
        edge_type = (
            np.asarray(raw["edge_type"], dtype=np.int64).reshape(-1)
            if "edge_type" in raw
            else np.zeros(e, np.int64)
        )
        edge_timestamp = (
            np.asarray(raw["edge_timestamp"], dtype=np.float32).reshape(-1)
            if "edge_timestamp" in raw
            else np.zeros(e, np.float32)
        )
        if edge_type.size != e:
            edge_type = np.resize(edge_type, e)
        if edge_timestamp.size != e:
            edge_timestamp = np.resize(edge_timestamp, e)

        if "time_step" in raw:
            node_timestamp = np.asarray(raw["time_step"], dtype=np.float32).reshape(-1)
        else:
            node_timestamp = np.zeros(n, dtype=np.float32)
            counts = np.zeros(n, dtype=np.float32)
            np.add.at(node_timestamp, edge_index[0], edge_timestamp)
            np.add.at(node_timestamp, edge_index[1], edge_timestamp)
            np.add.at(counts, edge_index[0], 1.0)
            np.add.at(counts, edge_index[1], 1.0)
            node_timestamp /= np.maximum(counts, 1.0)

        legacy_s1 = None
        for key in ("risk_scores", "risk_scores_s1", "stage1_scores"):
            if key in raw:
                legacy_s1 = np.asarray(raw[key], dtype=np.float32).reshape(-1)
                break

        legacy_s2 = None
        for key in ("risk_scores_s2", "stage2_scores"):
            if key in raw:
                legacy_s2 = np.asarray(raw[key], dtype=np.float32).reshape(-1)
                break

        if stage2_path is not None:
            stage2 = Path(stage2_path)
        elif supplied.is_dir():
            stage2 = _first_existing(
                supplied,
                [
                    "all_node_rankings_nograph_staticfair.npz",
                    "all_node_rankings_nograph_staticfair.csv",
                ],
            )
        else:
            stage2 = None
        if stage2 is not None and stage2.exists():
            legacy_s2 = cls._load_stage2_scores(stage2, n)

        return cls(
            x=x,
            y=y,
            edge_index=edge_index,
            train_mask=train_mask & ((y == 0) | (y == 1)),
            valid_mask=valid_mask & ((y == 0) | (y == 1)),
            test_mask=test_mask & ((y == 0) | (y == 1)),
            edge_type=edge_type,
            edge_timestamp=edge_timestamp,
            node_timestamp=node_timestamp,
            legacy_s1=legacy_s1,
            legacy_s2=legacy_s2,
            source_path=str(source),
        )

    @staticmethod
    def _load_stage2_scores(path: Path, n: int) -> np.ndarray:
        if path.suffix.lower() == ".npz":
            raw = np.load(path, allow_pickle=True)
            for key in ("risk_scores", "risk_scores_s2", "stage2_scores", "scores"):
                if key in raw and len(raw[key]) == n:
                    return np.asarray(raw[key], dtype=np.float32).reshape(-1)
            raise KeyError(f"No Stage2 score array found in {path}")

        import pandas as pd

        frame = pd.read_csv(path)
        score_names = [
            c
            for c in frame.columns
            if c.lower() in {"risk_score", "risk_scores", "score", "stage2_score"}
        ]
        if not score_names:
            score_names = [c for c in frame.columns if "risk" in c.lower() or "score" in c.lower()]
        if not score_names:
            raise KeyError(f"No Stage2 score column found in {path}")
        scores = np.zeros(n, dtype=np.float32)
        node_names = [c for c in frame.columns if c.lower() in {"node", "node_id", "id", "idx"}]
        if node_names:
            scores[frame[node_names[0]].to_numpy(np.int64)] = frame[score_names[0]].to_numpy(
                np.float32
            )
        elif len(frame) == n:
            scores[:] = frame[score_names[0]].to_numpy(np.float32)
        else:
            raise ValueError(
                f"Stage2 CSV has {len(frame)} rows for {n} nodes and no node id column"
            )
        return scores


@dataclass(frozen=True)
class Action:
    action_id: int
    source: int
    neighbor: int
    edge_id: int
    direction: int
    hop: int


class GraphIndex:
    """Memory-conscious oriented adjacency used by all policies."""

    def __init__(self, data: GraphData):
        src, dst = data.edge_index
        oriented_source = np.concatenate([src, dst]).astype(np.int64, copy=False)
        oriented_neighbor = np.concatenate([dst, src]).astype(np.int64, copy=False)
        oriented_edge = np.concatenate(
            [np.arange(data.num_edges), np.arange(data.num_edges)]
        ).astype(np.int64)
        oriented_direction = np.concatenate(
            [np.ones(data.num_edges, np.int8), -np.ones(data.num_edges, np.int8)]
        )
        order = np.argsort(oriented_source, kind="stable")
        self.source = oriented_source[order]
        self.neighbor = oriented_neighbor[order]
        self.edge_id = oriented_edge[order]
        self.direction = oriented_direction[order]
        self.action_id = np.arange(2 * data.num_edges, dtype=np.int64)[order]
        counts = np.bincount(self.source, minlength=data.num_nodes)
        self.indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.out_degree = np.bincount(src, minlength=data.num_nodes).astype(np.int64)
        self.in_degree = np.bincount(dst, minlength=data.num_nodes).astype(np.int64)
        self.total_degree = self.out_degree + self.in_degree

    def actions_from(self, node: int, hop: int) -> list[Action]:
        lo, hi = int(self.indptr[node]), int(self.indptr[node + 1])
        return [
            Action(
                action_id=int(self.action_id[i]),
                source=node,
                neighbor=int(self.neighbor[i]),
                edge_id=int(self.edge_id[i]),
                direction=int(self.direction[i]),
                hop=hop,
            )
            for i in range(lo, hi)
        ]

    def candidate_actions(
        self,
        frontier_depth: dict[int, int],
        visited_nodes: set[int],
        used_actions: set[int],
        max_candidates: int,
        rng: np.random.Generator,
    ) -> list[Action]:
        candidates: list[Action] = []
        for source, depth in frontier_depth.items():
            for action in self.actions_from(source, depth + 1):
                if action.action_id in used_actions or action.neighbor in visited_nodes:
                    continue
                candidates.append(action)
        if len(candidates) > max_candidates:
            keep = rng.choice(len(candidates), size=max_candidates, replace=False)
            candidates = [candidates[int(i)] for i in keep]
        return candidates

    def connected_nodes(self) -> np.ndarray:
        return np.flatnonzero(self.total_degree > 0)
