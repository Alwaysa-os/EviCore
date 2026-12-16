from __future__ import annotations

import unittest

import numpy as np
import torch

from evicore.config import CoreConfig, EvidenceConfig, NavigatorConfig
from evicore.core import MinimalSufficientCoreExtractor
from evicore.data import GraphData, GraphIndex
from evicore.evidence import EvidencePosteriorModel
from evicore.metrics import evaluate_binary
from evicore.navigator import (
    BoundaryCoreValueModel,
    CounterfactualConsensusSelector,
    PolicyRunner,
    boundary_ranking_loss,
    confidence_polarity,
    discounted_core_returns,
    observation_redundancy,
    transport_increment,
)
from evicore.representation import EvidenceFeatureBuilder, TraversalState


def toy_data() -> GraphData:
    rng = np.random.default_rng(7)
    n = 12
    edges = np.array(
        [[0, 1, 1, 2, 3, 4, 6, 7, 8, 9], [1, 2, 3, 4, 5, 5, 7, 8, 9, 10]],
        dtype=np.int64,
    )
    y = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64)
    return GraphData(
        x=rng.normal(size=(n, 4)).astype(np.float32),
        y=y,
        edge_index=edges,
        train_mask=np.arange(n) < 6,
        valid_mask=(np.arange(n) >= 6) & (np.arange(n) < 9),
        test_mask=np.arange(n) >= 9,
        edge_type=np.arange(edges.shape[1], dtype=np.int64) % 3,
        edge_timestamp=np.arange(edges.shape[1], dtype=np.float32),
        node_timestamp=np.arange(n, dtype=np.float32),
    )


class InvariantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = toy_data()
        self.graph = GraphIndex(self.data)
        self.builder = EvidenceFeatureBuilder(self.data, self.graph, type_buckets=4)

    def test_oriented_graph_and_frontier_expansion(self) -> None:
        state = TraversalState.start(0)
        candidates = self.builder.candidates(state, 10, np.random.default_rng(1))
        self.assertEqual({a.neighbor for a in candidates}, {1})
        action = candidates[0]
        state.add(action, self.builder.observe(0, action))
        expanded = self.builder.candidates(state, 10, np.random.default_rng(1))
        self.assertIn(2, {a.neighbor for a in expanded})
        self.assertIn(3, {a.neighbor for a in expanded})

    def test_empty_evidence_has_exactly_zero_delta(self) -> None:
        config = EvidenceConfig(hidden_dim=16, dropout=0.0, epochs=1)
        model = EvidencePosteriorModel(self.data.x.shape[1], self.builder.state_dim, config)
        prior = np.linspace(-2.0, 2.0, self.data.num_nodes).astype(np.float32)
        state = np.zeros((self.data.num_nodes, self.builder.state_dim), dtype=np.float32)
        posterior = model.predict_batch(self.data.x, state, prior)
        np.testing.assert_allclose(posterior, prior, atol=1e-7)

    def test_structure_view_keeps_descriptors_and_masks_attributes(self) -> None:
        config = EvidenceConfig(type_buckets=4, hidden_dim=16, dropout=0.0, epochs=1)
        model = EvidencePosteriorModel(self.data.x.shape[1], self.builder.state_dim, config)
        sequence = torch.ones((2, config.rollout_steps, self.builder.observation_dim))
        structure = model._structure_sequence(sequence)
        self.assertTrue(torch.all(structure[:, :, : self.builder.descriptor_dim] == 1.0))
        self.assertTrue(torch.all(structure[:, :, self.builder.descriptor_dim :] == 0.0))

    def test_direction_loss_is_class_balanced(self) -> None:
        config = EvidenceConfig(
            hidden_dim=16,
            dropout=0.0,
            epochs=1,
            progress_margin=0.0,
        )
        model = EvidencePosteriorModel(self.data.x.shape[1], self.builder.state_dim, config)
        prior = torch.zeros(4)
        label = torch.tensor([1.0, 0.0, 0.0, 0.0])
        posterior = torch.tensor([-2.0, 0.0, 0.0, 0.0])
        loss = model._signed_margin_loss(posterior, prior, label)
        self.assertAlmostEqual(float(loss), 1.0)

    def test_robust_set_loss_responds_to_worst_candidate(self) -> None:
        config = EvidenceConfig(
            hidden_dim=16,
            dropout=0.0,
            epochs=1,
            progress_margin=0.1,
            robust_set_temperature=12.0,
        )
        model = EvidencePosteriorModel(self.data.x.shape[1], self.builder.state_dim, config)
        prior = torch.zeros(4)
        label = torch.ones(4)
        group = torch.zeros(4, dtype=torch.long)
        good = model._robust_set_loss(torch.tensor([0.5, 0.4, 0.3, 0.2]), prior, label, group)
        bad_tail = model._robust_set_loss(torch.tensor([0.5, 0.4, 0.3, -0.2]), prior, label, group)
        self.assertLess(float(good), float(bad_tail))

    def test_quality_gated_direction_keeps_a_small_nonstructural_floor(self) -> None:
        config = EvidenceConfig(
            hidden_dim=16,
            dropout=0.0,
            epochs=1,
            progress_margin=0.1,
            direction_quality_floor=0.15,
            structure_span_threshold=0.01,
        )
        model = EvidencePosteriorModel(self.data.x.shape[1], self.builder.state_dim, config)
        posterior = torch.tensor([0.05, -0.05])
        prior = torch.zeros(2)
        label = torch.tensor([1.0, 0.0])
        zero_quality = torch.zeros(2)
        loss = model._quality_gated_direction_loss(posterior, prior, label, zero_quality)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_structural_pair_loss_penalizes_order_reversal(self) -> None:
        config = EvidenceConfig(
            hidden_dim=16,
            dropout=0.0,
            epochs=1,
            structural_pair_margin=0.1,
            structural_pair_threshold=0.01,
        )
        model = EvidencePosteriorModel(self.data.x.shape[1], self.builder.state_dim, config)
        prior = torch.zeros(3)
        label = torch.ones(3)
        group = torch.zeros(3, dtype=torch.long)
        structure = torch.tensor([0.1, 0.2, 0.3])
        aligned = torch.tensor([0.1, 0.2, 0.3])
        reversed_response = torch.tensor([0.3, 0.2, 0.1])
        aligned_loss = model._structural_pair_loss(aligned, structure, prior, label, group)
        reversed_loss = model._structural_pair_loss(
            reversed_response, structure, prior, label, group
        )
        self.assertLess(float(aligned_loss), float(reversed_loss))

    def test_observation_excludes_legacy_risk_scores(self) -> None:
        action = self.graph.actions_from(0, 1)[0]
        observed = self.builder.observe(0, action)
        self.assertEqual(observed.shape, (self.builder.observation_dim,))
        self.assertEqual(
            self.builder.observation_dim, self.builder.descriptor_dim + 4 * self.data.x.shape[1]
        )

    def test_boundary_loss_rewards_correct_direction(self) -> None:
        boundary = -1.0
        self.assertLess(
            boundary_ranking_loss(1, 0.0, boundary),
            boundary_ranking_loss(1, -2.0, boundary),
        )
        self.assertLess(
            boundary_ranking_loss(0, -2.0, boundary),
            boundary_ranking_loss(0, 0.0, boundary),
        )

    def test_discounted_return_propagates_future_and_core_credit(self) -> None:
        result = discounted_core_returns([1.0, 2.0], [0.5, -0.5], 0.5, 2.0)
        np.testing.assert_allclose(result, np.array([2.5, 1.0], dtype=np.float32))

    def test_redundancy_is_cosine_overlap(self) -> None:
        observation = np.array([1.0, 0.0], dtype=np.float32)
        self.assertEqual(observation_redundancy(observation, []), 0.0)
        self.assertAlmostEqual(
            observation_redundancy(
                observation,
                [
                    np.array([0.0, 1.0], dtype=np.float32),
                    np.array([2.0, 0.0], dtype=np.float32),
                ],
            ),
            1.0,
        )

    def test_deleting_parent_removes_disconnected_descendants(self) -> None:
        state = TraversalState.start(0)
        first = self.graph.actions_from(0, 1)[0]
        state.add(first, self.builder.observe(0, first))
        second = next(action for action in self.graph.actions_from(1, 2) if action.neighbor == 2)
        state.add(second, self.builder.observe(0, second))
        connected = BoundaryCoreValueModel._connected_indices_after_deletion(0, state.actions, 0)
        self.assertEqual(connected, [])

    def test_fixed_budget_ignores_negative_stop_value(self) -> None:
        class NegativeValue:
            @staticmethod
            def predict_distribution(features: np.ndarray):
                size = len(features)
                negative = -np.ones(size, dtype=np.float32)
                return negative, np.zeros(size, dtype=np.float32), negative

        evidence = EvidencePosteriorModel(
            self.data.x.shape[1],
            self.builder.state_dim,
            EvidenceConfig(hidden_dim=16, dropout=0.0, epochs=1, rollout_steps=3),
        )
        prior_probability = np.full(self.data.num_nodes, 0.1, dtype=np.float32)
        prior_logit = np.full(self.data.num_nodes, -2.0, dtype=np.float32)
        runner = PolicyRunner(
            self.data,
            self.builder,
            evidence,
            prior_probability,
            prior_logit,
            boundary_logit=-1.0,
            config=NavigatorConfig(max_steps=3, max_candidates=10),
            value_model=None,
            boundary_value_model=NegativeValue(),
        )
        adaptive = runner.run(0, "boundary_core")
        fixed = runner.run(0, "boundary_core_fixed")
        self.assertEqual(len(adaptive.ledger), 1)
        self.assertEqual(len(fixed.ledger), 3)

    def test_consensus_utility_changes_direction_with_fraud_belief(self) -> None:
        class FixedBelief:
            def __init__(self, probability: float):
                self.probability = probability

            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                return np.asarray([[1.0 - self.probability, self.probability]], dtype=np.float32)

        candidates = self.graph.actions_from(1, 1)[:2]
        after = np.asarray([-2.0, 0.0], dtype=np.float32)
        selector = CounterfactualConsensusSelector(NavigatorConfig(query_cost=0.0), seed=1)
        selector.model = FixedBelief(0.9)
        _, fraud_utility = selector.score_actions(self.data, candidates, -1.0, -1.0, after)
        selector.model = FixedBelief(0.1)
        _, normal_utility = selector.score_actions(self.data, candidates, -1.0, -1.0, after)
        self.assertEqual(int(np.argmax(fraud_utility)), 1)
        self.assertEqual(int(np.argmax(normal_utility)), 0)

    def test_fixed_consensus_uses_direction_threshold_inside_stop_band(self) -> None:
        class FixedBelief:
            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                return np.asarray([[0.4, 0.6]], dtype=np.float32)

        candidates = self.graph.actions_from(1, 1)[:2]
        after = np.asarray([-2.0, 0.0], dtype=np.float32)
        selector = CounterfactualConsensusSelector(NavigatorConfig(query_cost=0.0), seed=1)
        selector.model = FixedBelief()
        selector.direction_threshold = 0.55
        selector.down_threshold = 0.4
        selector.up_threshold = 0.8
        _, adaptive_utility = selector.score_actions(
            self.data, candidates, -1.0, -1.0, after, allow_stop=True
        )
        _, fixed_utility = selector.score_actions(
            self.data, candidates, -1.0, -1.0, after, allow_stop=False
        )
        self.assertTrue(np.all(adaptive_utility < 0.0))
        self.assertEqual(int(np.argmax(fixed_utility)), 1)

    def test_consensus_weights_balance_query_classes(self) -> None:
        labels = np.asarray([1, 1, 0, 0, 0], dtype=np.int64)
        query_ids = np.asarray([10, 10, 20, 20, 30], dtype=np.int64)
        weights = CounterfactualConsensusSelector._query_class_balanced_weights(labels, query_ids)
        self.assertAlmostEqual(float(weights[labels == 1].sum()), 2.5)
        self.assertAlmostEqual(float(weights[labels == 0].sum()), 2.5)

    def test_probability_centering_maps_direction_threshold_to_half(self) -> None:
        values = CounterfactualConsensusSelector._center_probability(
            np.asarray([0.0, 0.7, 1.0]), 0.7
        )
        np.testing.assert_allclose(values, np.asarray([0.0, 0.5, 1.0]))

    def test_confidence_polarity_is_signed_tempered_and_bounded(self) -> None:
        self.assertAlmostEqual(confidence_polarity(0.5, 0.5), 0.0)
        self.assertAlmostEqual(confidence_polarity(0.625, 0.5), 0.5)
        self.assertAlmostEqual(confidence_polarity(0.375, 0.5), -0.5)
        self.assertAlmostEqual(confidence_polarity(1.0, 0.5), 1.0)

    def test_certified_residual_preserves_uncertain_and_agreeing_evidence(self) -> None:
        uncertain, uncertain_gate, _ = transport_increment(
            -0.2, 0.0, "certified_residual", 1.0, 1.5
        )
        agreeing, agreeing_gate, _ = transport_increment(0.2, 0.9, "certified_residual", 0.5, 1.5)
        conflict, conflict_gate, _ = transport_increment(-0.2, 0.9, "certified_residual", 0.5, 1.5)
        self.assertAlmostEqual(uncertain, -0.3)
        self.assertAlmostEqual(uncertain_gate, 1.0)
        self.assertAlmostEqual(agreeing, 0.1)
        self.assertAlmostEqual(agreeing_gate, 1.0)
        self.assertAlmostEqual(conflict, 0.0)
        self.assertAlmostEqual(conflict_gate, 0.0)

    def test_rank_invariant_signature_ignores_affine_logit_scale(self) -> None:
        selector = CounterfactualConsensusSelector(
            NavigatorConfig(consensus_signature_mode="rank_invariant"), seed=1
        )
        selector.signature_reference = np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0])
        candidates = self.graph.actions_from(1, 1)[:2]
        original = selector.response_signature(
            self.data, candidates, -0.5, 0.25, np.asarray([-1.5, 1.5])
        )
        selector.signature_reference = 3.0 * selector.signature_reference + 4.0
        transformed = selector.response_signature(
            self.data,
            candidates,
            3.0 * -0.5 + 4.0,
            3.0 * 0.25 + 4.0,
            3.0 * np.asarray([-1.5, 1.5]) + 4.0,
        )
        np.testing.assert_allclose(original, transformed, atol=1e-7)

    def test_relative_regret_auto_starts_disabled_until_validation_gate(self) -> None:
        selector = CounterfactualConsensusSelector(
            NavigatorConfig(consensus_action_calibration="relative_regret_auto"),
            seed=1,
        )
        self.assertFalse(selector.action_calibration_active)

    def test_binary_metrics_report_threshold_and_topk_f1(self) -> None:
        metrics = evaluate_binary(
            np.asarray([1, 0, 1, 0]),
            np.asarray([0.9, 0.8, 0.7, 0.1]),
            recall_k_rate=0.5,
        )
        self.assertAlmostEqual(metrics["precision_at_0.5"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["recall_at_0.5"], 1.0)
        self.assertAlmostEqual(metrics["f1_at_0.5"], 0.8)
        self.assertAlmostEqual(metrics["precision_at_2"], 0.5)
        self.assertAlmostEqual(metrics["recall_at_2"], 0.5)
        self.assertAlmostEqual(metrics["f1_at_2"], 0.5)

    def test_transport_core_replays_the_same_update_law(self) -> None:
        class FixedSelector:
            @staticmethod
            def score_actions(
                data,
                candidates,
                current_logit,
                boundary_logit,
                after_logits,
                allow_stop=True,
                objective_override=None,
            ):
                del data, current_logit, boundary_logit, allow_stop
                return 0.625, np.arange(len(after_logits), dtype=np.float32)

        evidence = EvidencePosteriorModel(
            self.data.x.shape[1],
            self.builder.state_dim,
            EvidenceConfig(
                type_buckets=4,
                hidden_dim=16,
                dropout=0.0,
                epochs=1,
                rollout_steps=3,
            ),
        )
        prior_probability = np.full(self.data.num_nodes, 0.1, dtype=np.float32)
        prior_logit = np.full(self.data.num_nodes, -2.0, dtype=np.float32)
        runner = PolicyRunner(
            self.data,
            self.builder,
            evidence,
            prior_probability,
            prior_logit,
            boundary_logit=-1.0,
            config=NavigatorConfig(
                max_steps=2,
                max_candidates=10,
                transport_confidence_power=0.5,
            ),
            value_model=None,
            consensus_selector=FixedSelector(),
        )
        trajectory = runner.run(0, "consensus_transport_fixed")
        extractor = MinimalSufficientCoreExtractor(
            self.data,
            self.builder,
            evidence,
            prior_logit,
            CoreConfig(),
        )
        replayed = extractor.posterior_for_indices(trajectory, list(range(len(trajectory.ledger))))
        self.assertAlmostEqual(replayed, trajectory.final_logit, places=6)
        self.assertTrue(all(np.isfinite(step.raw_posterior_after) for step in trajectory.ledger))


if __name__ == "__main__":
    unittest.main()
