from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import Action, GraphData, GraphIndex
from .metrics import binary_entropy_from_logit, sigmoid


@dataclass
class TraversalState:
    query: int
    frontier_depth: dict[int, int] = field(default_factory=dict)
    visited_nodes: set[int] = field(default_factory=set)
    used_actions: set[int] = field(default_factory=set)
    actions: list[Action] = field(default_factory=list)
    observations: list[np.ndarray] = field(default_factory=list)

    @classmethod
    def start(cls, query: int) -> "TraversalState":
        return cls(query=query, frontier_depth={query: 0}, visited_nodes={query})

    def add(self, action: Action, observation: np.ndarray) -> None:
        self.actions.append(action)
        self.observations.append(observation)
        self.used_actions.add(action.action_id)
        self.visited_nodes.add(action.neighbor)
        self.frontier_depth[action.neighbor] = action.hop


class EvidenceFeatureBuilder:
    """Separates cheap navigation descriptors from acquired graph evidence."""

    def __init__(
        self,
        data: GraphData,
        graph: GraphIndex,
        type_buckets: int = 8,
        structure_relation_features: bool = False,
    ):
        self.data = data
        self.graph = graph
        self.type_buckets = type_buckets
        self.structure_relation_features = structure_relation_features
        t_min = float(
            min(data.edge_timestamp.min(initial=0.0), data.node_timestamp.min(initial=0.0))
        )
        t_max = float(
            max(data.edge_timestamp.max(initial=1.0), data.node_timestamp.max(initial=1.0))
        )
        self.time_min = t_min
        self.time_scale = max(t_max - t_min, 1.0)
        out_log = np.log1p(self.graph.out_degree.astype(np.float32))
        in_log = np.log1p(self.graph.in_degree.astype(np.float32))
        self.out_degree_scale = max(float(np.quantile(out_log, 0.95)), 1.0)
        self.in_degree_scale = max(float(np.quantile(in_log, 0.95)), 1.0)
        self.descriptor_dim = 2 + type_buckets + 8 + (2 if structure_relation_features else 0)
        self.observation_dim = self.descriptor_dim + 4 * data.x.shape[1]
        self.state_dim = 1 + 4 * self.observation_dim

    def descriptor(self, query: int, action: Action) -> np.ndarray:
        edge_type = int(self.data.edge_type[action.edge_id]) % self.type_buckets
        one_hot_type = np.zeros(self.type_buckets, dtype=np.float32)
        one_hot_type[edge_type] = 1.0
        edge_time = (
            float(self.data.edge_timestamp[action.edge_id]) - self.time_min
        ) / self.time_scale
        query_time = (float(self.data.node_timestamp[query]) - self.time_min) / self.time_scale
        rel_time = edge_time - query_time
        values = np.array(
            [
                1.0 if action.direction > 0 else 0.0,
                1.0 if action.direction < 0 else 0.0,
                edge_time,
                rel_time,
                abs(rel_time),
                np.log1p(self.graph.out_degree[action.source]) / 10.0,
                np.log1p(self.graph.in_degree[action.source]) / 10.0,
                np.log1p(self.graph.out_degree[action.neighbor]) / 10.0,
                np.log1p(self.graph.in_degree[action.neighbor]) / 10.0,
                min(action.hop, 10) / 10.0,
            ],
            dtype=np.float32,
        )
        descriptor = np.concatenate([values[:2], one_hot_type, values[2:]])
        if self.structure_relation_features:
            source_out = np.log1p(float(self.graph.out_degree[action.source]))
            neighbor_out = np.log1p(float(self.graph.out_degree[action.neighbor]))
            source_in = np.log1p(float(self.graph.in_degree[action.source]))
            neighbor_in = np.log1p(float(self.graph.in_degree[action.neighbor]))
            relation = np.asarray(
                [
                    (neighbor_out - source_out) / self.out_degree_scale,
                    (neighbor_in - source_in) / self.in_degree_scale,
                ],
                dtype=np.float32,
            )
            descriptor = np.concatenate([descriptor, relation])
        return descriptor

    def observe(self, query: int, action: Action) -> np.ndarray:
        q = self.data.x[query]
        source = self.data.x[action.source]
        neighbor = self.data.x[action.neighbor]
        observation = np.concatenate(
            [
                self.descriptor(query, action),
                neighbor,
                neighbor - q,
                np.abs(neighbor - q),
                source - neighbor,
            ]
        )
        return np.clip(np.nan_to_num(observation), -20.0, 20.0).astype(np.float32)

    def summarize(self, observations: list[np.ndarray]) -> np.ndarray:
        if not observations:
            return np.zeros(self.state_dim, dtype=np.float32)
        matrix = np.stack(observations, axis=0)
        summary = np.concatenate(
            [
                np.array([np.log1p(len(observations)) / 3.0], dtype=np.float32),
                matrix.mean(axis=0),
                matrix.std(axis=0),
                np.max(np.abs(matrix), axis=0),
                matrix[-1],
            ]
        )
        return summary.astype(np.float32)

    def pad_sequence(self, observations: list[np.ndarray], max_steps: int) -> np.ndarray:
        sequence = np.zeros((max_steps, self.observation_dim), dtype=np.float32)
        if observations:
            take = min(len(observations), max_steps)
            sequence[:take] = np.stack(observations[:take], axis=0)
        return sequence

    def navigation_features(
        self,
        query: int,
        action: Action,
        state_summary: np.ndarray,
        posterior_logit: float,
        boundary_logit: float,
        candidate_logit: float | None = None,
        redundancy: float = 0.0,
    ) -> np.ndarray:
        if candidate_logit is None:
            candidate_logit = posterior_logit
        decision = np.array(
            [
                float(sigmoid(posterior_logit)),
                binary_entropy_from_logit(posterior_logit) / np.log(2.0),
                posterior_logit - boundary_logit,
                abs(posterior_logit - boundary_logit),
                float(sigmoid(candidate_logit)),
                candidate_logit - posterior_logit,
                binary_entropy_from_logit(posterior_logit)
                - binary_entropy_from_logit(candidate_logit),
                abs(candidate_logit - boundary_logit) - abs(posterior_logit - boundary_logit),
                float((candidate_logit >= boundary_logit) != (posterior_logit >= boundary_logit)),
                redundancy,
            ],
            dtype=np.float32,
        )
        return np.concatenate([self.descriptor(query, action), decision, state_summary]).astype(
            np.float32
        )

    def candidates(
        self,
        state: TraversalState,
        max_candidates: int,
        rng: np.random.Generator,
    ) -> list[Action]:
        return self.graph.candidate_actions(
            state.frontier_depth,
            state.visited_nodes,
            state.used_actions,
            max_candidates,
            rng,
        )
