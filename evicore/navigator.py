from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .config import NavigatorConfig
from .data import Action, GraphData
from .evidence import EvidencePosteriorModel, QuerySample
from .metrics import binary_entropy_from_logit, point_log_loss, sigmoid
from .representation import EvidenceFeatureBuilder, TraversalState


def is_consensus_policy(policy: str) -> bool:
    return policy.startswith(
        ("consensus_action", "consensus_transport", "consensus_expected", "consensus_regret")
    )


def is_transport_policy(policy: str) -> bool:
    return policy.startswith("consensus_transport")


def confidence_polarity(fraud_belief: float, power: float, confidence_floor: float = 0.0) -> float:
    """Map a centered class belief to a bounded signed transport coefficient."""
    if power <= 0.0:
        raise ValueError("transport_confidence_power must be positive")
    centered = float(np.clip(2.0 * fraud_belief - 1.0, -1.0, 1.0))
    floor = float(np.clip(confidence_floor, 0.0, 1.0))
    if abs(centered) < floor:
        return 0.0
    return float(np.sign(centered) * abs(centered) ** power)


def transport_response_gate(
    raw_delta: float,
    coefficient: float,
    mode: str,
    slope: float,
    floor: float,
) -> float:
    """Down-weight raw responses that contradict the CRCS transport polarity.

    The transport direction remains the CRCS decision.  The gate only controls
    how much contradictory encoder magnitude is admitted into the posterior.
    This keeps the original polarity transport intact while preventing a large
    raw response with the wrong sign from becoming a large false ranking move.
    """
    if mode == "none" or abs(raw_delta) <= 1e-12 or abs(coefficient) <= 1e-12:
        return 1.0
    if mode != "directional_sigmoid":
        raise ValueError(f"Unknown transport_response_gate mode: {mode}")
    slope = max(float(slope), 0.0)
    floor = float(np.clip(floor, 0.0, 1.0))
    signed_delta = float(np.sign(coefficient) * raw_delta)
    exponent = float(np.clip(slope * signed_delta, -40.0, 40.0))
    agreement = 1.0 / (1.0 + np.exp(-exponent))
    return float(floor + (1.0 - floor) * agreement)


def transport_direction_scale(coefficient: float, up_scale: float, down_scale: float) -> float:
    """Calibrate transport capacity by polarity without changing its direction."""
    scale = float(up_scale if coefficient >= 0.0 else down_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("transport direction scales must be finite and positive")
    return scale


def transport_increment(
    raw_delta: float,
    coefficient: float,
    update_mode: str,
    up_scale: float,
    down_scale: float,
    response_gate_mode: str = "none",
    response_slope: float = 8.0,
    response_floor: float = 0.1,
    conflict_scale: float = 0.0,
) -> tuple[float, float, float]:
    """Return the transport increment, response gate, and direction scale.

    ``certified_residual`` treats CRCS as a certificate rather than a second
    posterior. Uncertain states retain the encoder residual; confident states
    retain agreeing residuals and suppress or cautiously correct conflicts.
    """
    raw_delta = float(raw_delta)
    coefficient = float(coefficient)
    if update_mode == "polarity":
        direction_scale = transport_direction_scale(coefficient, up_scale, down_scale)
        gate = transport_response_gate(
            raw_delta,
            coefficient,
            response_gate_mode,
            response_slope,
            response_floor,
        )
        return (
            coefficient * abs(raw_delta) * direction_scale * gate,
            gate,
            direction_scale,
        )
    if update_mode != "certified_residual":
        raise ValueError(f"Unknown transport_update_mode: {update_mode}")

    # A zero coefficient means CRCS did not clear the confidence floor. In
    # that case the graph encoder remains the primary evidence source.
    if abs(coefficient) <= 1e-12:
        direction_scale = transport_direction_scale(raw_delta, up_scale, down_scale)
        return raw_delta * direction_scale, 1.0, direction_scale
    if coefficient * raw_delta >= 0.0:
        direction_scale = transport_direction_scale(raw_delta, up_scale, down_scale)
        return raw_delta * direction_scale, 1.0, direction_scale

    direction_scale = transport_direction_scale(coefficient, up_scale, down_scale)
    correction = float(np.clip(conflict_scale, 0.0, 1.0))
    return (
        correction * coefficient * abs(raw_delta) * direction_scale,
        correction,
        direction_scale,
    )


def boundary_ranking_loss(label: int, posterior_logit: float, boundary_logit: float) -> float:
    """Smooth top-K error: positives belong above the boundary and negatives below it."""
    signed_margin = (2 * int(label) - 1) * (posterior_logit - boundary_logit)
    return float(np.logaddexp(0.0, -signed_margin))


def observation_redundancy(
    observation: np.ndarray, previous_observations: list[np.ndarray]
) -> float:
    """Maximum non-negative cosine overlap with evidence already in the trajectory."""
    if not previous_observations:
        return 0.0
    candidate_norm = float(np.linalg.norm(observation))
    if candidate_norm <= 1e-8:
        return 0.0
    previous = np.stack(previous_observations)
    denominator = np.linalg.norm(previous, axis=1) * candidate_norm
    cosine = np.divide(
        previous @ observation,
        denominator,
        out=np.zeros(len(previous), dtype=np.float32),
        where=denominator > 1e-8,
    )
    return float(np.clip(np.max(cosine), 0.0, 1.0))


def discounted_core_returns(
    immediate_rewards: list[float],
    core_credits: list[float],
    discount: float,
    core_credit_weight: float,
) -> np.ndarray:
    """Back-propagate future boundary gains and action-level counterfactual credit."""
    if len(immediate_rewards) != len(core_credits):
        raise ValueError("Immediate rewards and core credits must have equal length")
    returns = np.zeros(len(immediate_rewards), dtype=np.float32)
    running = 0.0
    for idx in range(len(immediate_rewards) - 1, -1, -1):
        running = (
            float(immediate_rewards[idx])
            + discount * running
            + core_credit_weight * float(core_credits[idx])
        )
        returns[idx] = running
    return returns


@dataclass
class LedgerStep:
    step: int
    action: Action
    observation: np.ndarray
    posterior_before: float
    posterior_after: float
    evidence_increment: float
    entropy_reduction: float
    predicted_value: float
    acquisition_cost: float
    predicted_mean: float = 0.0
    predicted_uncertainty: float = 0.0
    redundancy: float = 0.0
    oracle_immediate_regret: float = float("nan")
    state_fraud_belief: float = float("nan")
    raw_posterior_before: float = float("nan")
    raw_posterior_after: float = float("nan")
    transport_coefficient: float = float("nan")
    transport_response_gate: float = float("nan")
    transport_direction_scale: float = float("nan")
    transport_update_mode: str = "polarity"
    transport_conflict_scale: float = 0.0
    transport_up_scale: float = 1.0
    transport_down_scale: float = 1.0

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "action_id": self.action.action_id,
            "source": self.action.source,
            "neighbor": self.action.neighbor,
            "edge_id": self.action.edge_id,
            "direction": self.action.direction,
            "hop": self.action.hop,
            "posterior_before": self.posterior_before,
            "posterior_after": self.posterior_after,
            "evidence_increment": self.evidence_increment,
            "entropy_reduction": self.entropy_reduction,
            "predicted_value": self.predicted_value,
            "predicted_mean": self.predicted_mean,
            "predicted_uncertainty": self.predicted_uncertainty,
            "redundancy": self.redundancy,
            "oracle_immediate_regret": self.oracle_immediate_regret,
            "state_fraud_belief": self.state_fraud_belief,
            "raw_posterior_before": self.raw_posterior_before,
            "raw_posterior_after": self.raw_posterior_after,
            "transport_coefficient": self.transport_coefficient,
            "transport_response_gate": self.transport_response_gate,
            "transport_direction_scale": self.transport_direction_scale,
            "transport_update_mode": self.transport_update_mode,
            "transport_conflict_scale": self.transport_conflict_scale,
            "transport_up_scale": self.transport_up_scale,
            "transport_down_scale": self.transport_down_scale,
            "acquisition_cost": self.acquisition_cost,
        }


@dataclass
class EvidenceTrajectory:
    query: int
    policy: str
    prior_logit: float
    final_logit: float
    boundary_logit: float
    ledger: list[LedgerStep] = field(default_factory=list)
    stop_reason: str = "budget"
    last_state_fraud_belief: float = float("nan")
    last_stop_value: float = float("nan")

    @property
    def evidence_progress(self) -> float:
        return self.final_logit - self.prior_logit

    @property
    def cost(self) -> float:
        return float(sum(item.acquisition_cost for item in self.ledger))

    def signed_progress(self, label: int) -> float:
        return float((2 * label - 1) * self.evidence_progress)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "policy": self.policy,
            "prior_logit": self.prior_logit,
            "final_logit": self.final_logit,
            "boundary_logit": self.boundary_logit,
            "evidence_progress": self.evidence_progress,
            "cost": self.cost,
            "stop_reason": self.stop_reason,
            "last_state_fraud_belief": self.last_state_fraud_belief,
            "last_stop_value": self.last_stop_value,
            "ledger": [item.to_dict() for item in self.ledger],
        }


class DecisionValueModel:
    """Predicts label-free action value from information available before acquisition."""

    def __init__(self, config: NavigatorConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        self.model = HistGradientBoostingRegressor(
            max_iter=config.max_iter,
            learning_rate=config.learning_rate,
            max_leaf_nodes=config.max_leaf_nodes,
            min_samples_leaf=config.min_samples_leaf,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
        self.training_rows = 0
        self.target_mean = float("nan")
        self.target_positive_rate = float("nan")

    def fit(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        sample: QuerySample,
        prior_probability: np.ndarray,
        prior_logit: np.ndarray,
        boundary_logit: float,
    ) -> dict[str, float]:
        features: list[np.ndarray] = []
        targets: list[float] = []
        weights: list[float] = []

        for offset, (query, query_weight) in enumerate(zip(sample.node_ids, sample.weights)):
            query = int(query)
            label = int(data.y[query])
            rng = np.random.default_rng(self.seed + 65537 * (offset + 1) + query)
            state = TraversalState.start(query)
            current_logit = float(prior_logit[query])

            for _ in range(self.config.states_per_query):
                candidates = builder.candidates(state, self.config.max_candidates, rng)
                if not candidates:
                    break
                if len(candidates) > self.config.actions_per_state:
                    keep = rng.choice(len(candidates), self.config.actions_per_state, replace=False)
                    candidates = [candidates[int(i)] for i in keep]
                current_summary = builder.summarize(state.observations)
                candidate_observations = [builder.observe(query, action) for action in candidates]
                candidate_summaries = np.stack(
                    [
                        builder.summarize(state.observations + [observation])
                        for observation in candidate_observations
                    ]
                )
                candidate_sequences = np.stack(
                    [
                        builder.pad_sequence(
                            state.observations + [observation], evidence.config.rollout_steps
                        )
                        for observation in candidate_observations
                    ]
                )
                after_logits = evidence.predict_batch(
                    np.repeat(data.x[query][None, :], len(candidates), axis=0),
                    candidate_summaries,
                    np.full(len(candidates), prior_logit[query], dtype=np.float32),
                    candidate_sequences,
                )
                before_loss = point_log_loss(label, current_logit)
                for action, after in zip(candidates, after_logits):
                    signed_gain = (2 * label - 1) * (float(after) - current_logit)
                    utility = (
                        before_loss
                        - point_log_loss(label, float(after))
                        + self.config.rank_gain_weight * signed_gain
                        - self.config.query_cost
                    )
                    features.append(
                        builder.navigation_features(
                            query,
                            action,
                            current_summary,
                            current_logit,
                            boundary_logit,
                            float(after),
                        )
                    )
                    targets.append(float(utility))
                    weights.append(float(query_weight))

                # A mixed behavior rollout prevents training only on the learned policy's support.
                if (offset + len(state.actions)) % 2 == 0:
                    chosen_idx = int(rng.integers(len(candidates)))
                else:
                    chosen_idx = int(np.argmax([prior_probability[a.neighbor] for a in candidates]))
                chosen = candidates[chosen_idx]
                state.add(chosen, candidate_observations[chosen_idx])
                current_logit = float(after_logits[chosen_idx])

        if not targets:
            raise ValueError("No navigator training actions were generated")
        matrix = np.asarray(features, dtype=np.float32)
        target = np.asarray(targets, dtype=np.float32)
        sample_weight = np.asarray(weights, dtype=np.float32)
        self.model.fit(matrix, target, sample_weight=sample_weight)
        self.training_rows = len(target)
        self.target_mean = float(np.average(target, weights=sample_weight))
        self.target_positive_rate = float(np.average(target > 0.0, weights=sample_weight))
        return {
            "training_rows": self.training_rows,
            "target_mean": self.target_mean,
            "target_positive_rate": self.target_positive_rate,
        }

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict(features).astype(np.float32)


class BoundaryCoreValueModel:
    """Learns action value from ranking-boundary return and dynamic-core necessity."""

    def __init__(self, config: NavigatorConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        self.models: list[HistGradientBoostingRegressor] = []
        self.training_rows = 0
        self.target_mean = float("nan")
        self.target_positive_rate = float("nan")

    def _new_model(self, member: int) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=self.config.max_iter,
            learning_rate=self.config.learning_rate,
            max_leaf_nodes=self.config.max_leaf_nodes,
            min_samples_leaf=self.config.min_samples_leaf,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=self.seed + 104729 * (member + 1),
        )

    @staticmethod
    def _connected_indices_after_deletion(
        query: int, actions: list[Action], remove_idx: int
    ) -> list[int]:
        reachable = {query}
        connected: list[int] = []
        for idx, action in enumerate(actions):
            if idx == remove_idx or action.source not in reachable:
                continue
            connected.append(idx)
            reachable.add(action.neighbor)
        return connected

    @staticmethod
    def _posterior_for_observations(
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        query: int,
        prior_logit: np.ndarray,
        observations: list[np.ndarray],
    ) -> float:
        summary = builder.summarize(observations)
        sequence = builder.pad_sequence(observations, evidence.config.rollout_steps)
        return evidence.posterior(data.x[query], summary, float(prior_logit[query]), sequence)

    def fit(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        sample: QuerySample,
        prior_probability: np.ndarray,
        prior_logit: np.ndarray,
        boundary_logit: float,
    ) -> dict[str, float]:
        features: list[np.ndarray] = []
        targets: list[float] = []
        weights: list[float] = []
        immediate_all: list[float] = []
        core_credit_all: list[float] = []

        for offset, (query, query_weight) in enumerate(zip(sample.node_ids, sample.weights)):
            query = int(query)
            label = int(data.y[query])
            rng = np.random.default_rng(self.seed + 99991 * (offset + 1) + query)
            state = TraversalState.start(query)
            current_logit = float(prior_logit[query])
            trajectory_features: list[np.ndarray] = []
            immediate_rewards: list[float] = []

            for step in range(self.config.states_per_query):
                candidates = builder.candidates(state, self.config.max_candidates, rng)
                if not candidates:
                    break
                if len(candidates) > self.config.actions_per_state:
                    keep = rng.choice(len(candidates), self.config.actions_per_state, replace=False)
                    candidates = [candidates[int(i)] for i in keep]
                current_summary = builder.summarize(state.observations)
                candidate_observations = [builder.observe(query, action) for action in candidates]
                candidate_redundancy = [
                    observation_redundancy(observation, state.observations)
                    for observation in candidate_observations
                ]
                candidate_summaries = np.stack(
                    [
                        builder.summarize(state.observations + [observation])
                        for observation in candidate_observations
                    ]
                )
                candidate_sequences = np.stack(
                    [
                        builder.pad_sequence(
                            state.observations + [observation], evidence.config.rollout_steps
                        )
                        for observation in candidate_observations
                    ]
                )
                after_logits = evidence.predict_batch(
                    np.repeat(data.x[query][None, :], len(candidates), axis=0),
                    candidate_summaries,
                    np.full(len(candidates), prior_logit[query], dtype=np.float32),
                    candidate_sequences,
                )

                behavior = (offset + step) % 3
                if behavior == 0:
                    chosen_idx = int(rng.integers(len(candidates)))
                elif behavior == 1:
                    chosen_idx = int(
                        np.argmax([prior_probability[action.neighbor] for action in candidates])
                    )
                else:
                    chosen_idx = int(np.argmax(np.abs(after_logits - current_logit)))

                chosen_logit = float(after_logits[chosen_idx])
                redundancy = float(candidate_redundancy[chosen_idx])
                immediate = (
                    boundary_ranking_loss(label, current_logit, boundary_logit)
                    - boundary_ranking_loss(label, chosen_logit, boundary_logit)
                    - self.config.query_cost
                    - self.config.redundancy_weight * redundancy
                )
                trajectory_features.append(
                    builder.navigation_features(
                        query,
                        candidates[chosen_idx],
                        current_summary,
                        current_logit,
                        boundary_logit,
                        chosen_logit,
                        redundancy,
                    )
                )
                immediate_rewards.append(float(immediate))
                state.add(candidates[chosen_idx], candidate_observations[chosen_idx])
                current_logit = chosen_logit

            if not state.actions:
                continue

            full_logit = current_logit
            full_loss = boundary_ranking_loss(label, full_logit, boundary_logit)
            counterfactual_observations: list[list[np.ndarray]] = []
            for remove_idx in range(len(state.actions)):
                connected = self._connected_indices_after_deletion(query, state.actions, remove_idx)
                counterfactual_observations.append([state.observations[idx] for idx in connected])
            counterfactual_summaries = np.stack(
                [builder.summarize(items) for items in counterfactual_observations]
            )
            counterfactual_sequences = np.stack(
                [
                    builder.pad_sequence(items, evidence.config.rollout_steps)
                    for items in counterfactual_observations
                ]
            )
            without_logits = evidence.predict_batch(
                np.repeat(data.x[query][None, :], len(state.actions), axis=0),
                counterfactual_summaries,
                np.full(len(state.actions), prior_logit[query], dtype=np.float32),
                counterfactual_sequences,
            )
            core_credits = [
                boundary_ranking_loss(label, float(without_logit), boundary_logit) - full_loss
                for without_logit in without_logits
            ]

            returns = discounted_core_returns(
                immediate_rewards,
                core_credits,
                self.config.future_discount,
                self.config.core_credit_weight,
            )
            features.extend(trajectory_features)
            targets.extend(float(value) for value in returns)
            weights.extend([float(query_weight)] * len(returns))
            immediate_all.extend(immediate_rewards)
            core_credit_all.extend(core_credits)

        if not targets:
            raise ValueError("No boundary-core navigator training actions were generated")
        matrix = np.asarray(features, dtype=np.float32)
        target = np.asarray(targets, dtype=np.float32)
        sample_weight = np.asarray(weights, dtype=np.float32)
        ensemble_size = max(1, int(self.config.value_ensemble_size))
        bootstrap_size = max(
            2,
            min(
                len(target),
                int(np.ceil(len(target) * self.config.bootstrap_fraction)),
            ),
        )
        self.models.clear()
        for member in range(ensemble_size):
            rng = np.random.default_rng(self.seed + 130363 * (member + 1))
            indices = rng.choice(len(target), bootstrap_size, replace=True)
            model = self._new_model(member)
            model.fit(matrix[indices], target[indices], sample_weight=sample_weight[indices])
            self.models.append(model)

        self.training_rows = len(target)
        self.target_mean = float(np.average(target, weights=sample_weight))
        self.target_positive_rate = float(np.average(target > 0.0, weights=sample_weight))
        immediate = np.asarray(immediate_all, dtype=np.float32)
        core_credit = np.asarray(core_credit_all, dtype=np.float32)
        return {
            "training_rows": self.training_rows,
            "target_mean": self.target_mean,
            "target_positive_rate": self.target_positive_rate,
            "immediate_reward_mean": float(np.average(immediate, weights=sample_weight)),
            "core_credit_mean": float(np.average(core_credit, weights=sample_weight)),
            "positive_core_credit_rate": float(
                np.average(core_credit > 0.0, weights=sample_weight)
            ),
            "ensemble_size": len(self.models),
        }

    def predict_distribution(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.models:
            raise RuntimeError("Boundary-core value model is not fitted")
        predictions = np.stack([model.predict(features) for model in self.models], axis=0).astype(
            np.float32
        )
        mean = predictions.mean(axis=0)
        uncertainty = predictions.std(axis=0)
        score = mean + self.config.ucb_weight * uncertainty
        return mean, uncertainty, score.astype(np.float32)


class CounterfactualConsensusSelector:
    """Infers one state direction from the full candidate-response set, then acts analytically."""

    def __init__(self, config: NavigatorConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        self.model = self._new_model(seed)
        self.training_rows = 0
        self.direction_threshold = 0.5
        self.transport_threshold = 0.5
        self.down_threshold = 0.25
        self.up_threshold = 0.75
        self.signature_reference = np.asarray([], dtype=np.float64)
        self.action_model = HistGradientBoostingRegressor(
            max_iter=config.max_iter,
            learning_rate=config.learning_rate,
            max_leaf_nodes=config.max_leaf_nodes,
            min_samples_leaf=config.min_samples_leaf,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed + 8191,
        )
        self.builder: EvidenceFeatureBuilder | None = None
        self.prior_probability = np.asarray([], dtype=np.float64)
        self.action_calibration_active = config.consensus_action_calibration == "relative_regret"

    def _new_model(self, random_state: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=self.config.max_iter,
            learning_rate=self.config.learning_rate,
            max_leaf_nodes=self.config.max_leaf_nodes,
            min_samples_leaf=self.config.min_samples_leaf,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=random_state,
        )

    @staticmethod
    def _center_probability(probability: np.ndarray | float, threshold: float) -> np.ndarray:
        """Map the learned decision threshold to 0.5 without changing order."""
        values = np.asarray(probability, dtype=np.float64)
        centered = np.where(
            values <= threshold,
            0.5 * values / max(threshold, 1e-6),
            0.5 + 0.5 * (values - threshold) / max(1.0 - threshold, 1e-6),
        )
        return np.clip(centered, 0.0, 1.0)

    def response_signature(
        self,
        data: GraphData,
        candidates: list[Action],
        current_logit: float,
        boundary_logit: float,
        after_logits: np.ndarray,
    ) -> np.ndarray:
        after_values = np.asarray(after_logits, dtype=np.float64)
        if self.config.consensus_signature_mode == "raw":
            current_value = float(current_logit)
            boundary_value = float(boundary_logit)
            transformed_after = after_values
            current_probability = float(sigmoid(current_logit))
            current_entropy = binary_entropy_from_logit(current_logit) / np.log(2.0)
        elif self.config.consensus_signature_mode == "rank_invariant":
            if self.signature_reference.size == 0:
                raise RuntimeError("rank-invariant signature reference is not fitted")
            denominator = float(len(self.signature_reference) + 1)
            current_value = float(
                (np.searchsorted(self.signature_reference, current_logit, side="right") + 0.5)
                / denominator
            )
            boundary_value = float(
                (np.searchsorted(self.signature_reference, boundary_logit, side="right") + 0.5)
                / denominator
            )
            transformed_after = (
                np.searchsorted(self.signature_reference, after_values, side="right") + 0.5
            ) / denominator
            current_probability = current_value
            current_entropy = float(
                -(
                    current_value * np.log(current_value + 1e-6)
                    + (1.0 - current_value) * np.log(1.0 - current_value + 1e-6)
                )
                / np.log(2.0)
            )
        else:
            raise ValueError(
                f"Unknown consensus_signature_mode: {self.config.consensus_signature_mode}"
            )
        delta = transformed_after - current_value
        quantile = np.quantile(delta, [0.0, 0.25, 0.5, 0.75, 1.0])
        crossed = (after_logits >= boundary_logit) != (current_logit >= boundary_logit)
        direction = np.asarray([action.direction for action in candidates], dtype=np.float64)
        hops = np.asarray([action.hop for action in candidates], dtype=np.float64)
        edge_types = np.asarray(
            [data.edge_type[action.edge_id] for action in candidates], dtype=np.int64
        )
        _, type_counts = np.unique(edge_types, return_counts=True)
        type_probability = type_counts / max(float(type_counts.sum()), 1.0)
        type_entropy = float(
            -np.sum(type_probability * np.log(type_probability + 1e-12))
            / max(np.log(max(len(type_counts), 2)), 1e-12)
        )
        return np.asarray(
            [
                current_probability,
                current_entropy,
                current_value - boundary_value,
                abs(current_value - boundary_value),
                np.log1p(len(candidates)) / 4.0,
                *quantile,
                float(delta.mean()),
                float(delta.std()),
                float(np.mean(delta > 0.0)),
                float(np.mean(crossed)),
                float(np.mean(direction > 0.0)),
                float(np.mean(hops)) / 10.0,
                float(np.max(hops)) / 10.0,
                type_entropy,
            ],
            dtype=np.float32,
        )

    def _candidate_reliability_features(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        query: int,
        candidates: list[Action],
        current_logit: float,
        boundary_logit: float,
        after_logits: np.ndarray,
    ) -> np.ndarray:
        state_signature = self.response_signature(
            data, candidates, current_logit, boundary_logit, after_logits
        )
        after_values = np.asarray(after_logits, dtype=np.float64)
        if self.config.consensus_signature_mode == "rank_invariant":
            denominator = float(len(self.signature_reference) + 1)
            current_value = (
                np.searchsorted(self.signature_reference, current_logit, side="right") + 0.5
            ) / denominator
            transformed_after = (
                np.searchsorted(self.signature_reference, after_values, side="right") + 0.5
            ) / denominator
        else:
            current_value = float(current_logit)
            transformed_after = after_values
        delta = np.asarray(transformed_after - current_value, dtype=np.float64)
        center = float(np.median(delta))
        scale = max(float(np.median(np.abs(delta - center))) * 1.4826, 1e-6)
        robust_z = np.clip((delta - center) / scale, -6.0, 6.0)
        order = np.argsort(delta, kind="stable")
        response_rank = np.empty(len(delta), dtype=np.float64)
        response_rank[order] = np.linspace(0.0, 1.0, len(delta))

        if self.prior_probability.size != data.num_nodes:
            raise RuntimeError("candidate reliability prior reference is not fitted")
        neighbor_risk = np.asarray(
            [self.prior_probability[action.neighbor] for action in candidates],
            dtype=np.float64,
        )
        risk_order = np.argsort(neighbor_risk, kind="stable")
        neighbor_rank = np.empty(len(neighbor_risk), dtype=np.float64)
        neighbor_rank[risk_order] = np.linspace(0.0, 1.0, len(neighbor_risk))
        crossed = ((after_values >= boundary_logit) != (current_logit >= boundary_logit)).astype(
            np.float64
        )
        root_descriptors = np.stack([builder.descriptor(query, action) for action in candidates])
        if self.config.consensus_action_feature_mode == "invariant":
            root_descriptors = root_descriptors.copy()
            # The first descriptor after direction and relation type is the
            # absolute edge timestamp. Relative time, degree and hop remain.
            absolute_time_index = 2 + builder.type_buckets
            root_descriptors[:, absolute_time_index] = 0.0
            neighbor_risk_feature = np.zeros_like(neighbor_risk)
        elif self.config.consensus_action_feature_mode == "full":
            neighbor_risk_feature = neighbor_risk
        else:
            raise ValueError(
                "Unknown consensus_action_feature_mode: "
                f"{self.config.consensus_action_feature_mode}"
            )
        candidate_specific = np.column_stack(
            [
                delta,
                delta - center,
                robust_z,
                response_rank,
                neighbor_risk_feature,
                neighbor_rank,
                crossed,
            ]
        )
        return np.concatenate(
            [
                np.repeat(state_signature[None, :], len(candidates), axis=0),
                root_descriptors,
                candidate_specific.astype(np.float32),
            ],
            axis=1,
        ).astype(np.float32)

    @staticmethod
    def _query_class_balanced_weights(labels: np.ndarray, query_ids: np.ndarray) -> np.ndarray:
        unique_query, inverse, counts = np.unique(
            query_ids, return_inverse=True, return_counts=True
        )
        del unique_query
        weights = 1.0 / counts[inverse].astype(np.float64)
        for label in (0, 1):
            take = labels == label
            total = float(weights[take].sum())
            if total > 0.0:
                weights[take] *= 0.5 / total
        weights /= max(float(weights.mean()), 1e-12)
        return weights.astype(np.float32)

    def _collect_state_dataset(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        sample: QuerySample,
        prior_probability: np.ndarray,
        prior_logit: np.ndarray,
        boundary_logit: float,
        seed_offset: int,
    ) -> tuple[np.ndarray, ...]:
        features: list[np.ndarray] = []
        labels: list[int] = []
        query_ids: list[int] = []
        up_actual_rewards: list[float] = []
        down_actual_rewards: list[float] = []
        up_predicted_rewards: list[float] = []
        down_predicted_rewards: list[float] = []
        up_response_magnitudes: list[float] = []
        down_response_magnitudes: list[float] = []
        action_features: list[np.ndarray] = []
        action_quality: list[float] = []
        action_query_ids: list[int] = []
        action_state_ids: list[int] = []
        action_labels: list[int] = []

        for offset, query_value in enumerate(sample.node_ids):
            query = int(query_value)
            rng = np.random.default_rng(self.seed + seed_offset + 161803 * (offset + 1) + query)
            state = TraversalState.start(query)
            current_logit = float(prior_logit[query])
            for step in range(self.config.states_per_query):
                candidates = builder.candidates(state, self.config.max_candidates, rng)
                if not candidates:
                    break
                candidate_observations = [builder.observe(query, action) for action in candidates]
                candidate_summaries = np.stack(
                    [
                        builder.summarize(state.observations + [observation])
                        for observation in candidate_observations
                    ]
                )
                candidate_sequences = np.stack(
                    [
                        builder.pad_sequence(
                            state.observations + [observation],
                            evidence.config.rollout_steps,
                        )
                        for observation in candidate_observations
                    ]
                )
                after_logits = evidence.predict_batch(
                    np.repeat(data.x[query][None, :], len(candidates), axis=0),
                    candidate_summaries,
                    np.full(len(candidates), prior_logit[query], dtype=np.float32),
                    candidate_sequences,
                )
                features.append(
                    self.response_signature(
                        data,
                        candidates,
                        current_logit,
                        boundary_logit,
                        after_logits,
                    )
                )
                labels.append(int(data.y[query]))
                query_ids.append(query)
                positive_before = boundary_ranking_loss(1, current_logit, boundary_logit)
                negative_before = boundary_ranking_loss(0, current_logit, boundary_logit)
                positive_gain = np.asarray(
                    [
                        positive_before - boundary_ranking_loss(1, float(after), boundary_logit)
                        for after in after_logits
                    ],
                    dtype=np.float64,
                )
                negative_gain = np.asarray(
                    [
                        negative_before - boundary_ranking_loss(0, float(after), boundary_logit)
                        for after in after_logits
                    ],
                    dtype=np.float64,
                )
                up_index = int(np.argmax(positive_gain))
                down_index = int(np.argmax(negative_gain))
                label = int(data.y[query])
                up_actual_rewards.append(
                    float(
                        (positive_gain if label == 1 else negative_gain)[up_index]
                        - self.config.query_cost
                    )
                )
                down_actual_rewards.append(
                    float(
                        (positive_gain if label == 1 else negative_gain)[down_index]
                        - self.config.query_cost
                    )
                )
                up_predicted_rewards.append(float(positive_gain[up_index] - self.config.query_cost))
                down_predicted_rewards.append(
                    float(negative_gain[down_index] - self.config.query_cost)
                )
                up_response_magnitudes.append(abs(float(after_logits[up_index]) - current_logit))
                down_response_magnitudes.append(
                    abs(float(after_logits[down_index]) - current_logit)
                )

                if self.config.consensus_action_calibration in {
                    "relative_regret",
                    "relative_regret_auto",
                }:
                    actual_gain = positive_gain if label == 1 else negative_gain
                    span = float(actual_gain.max() - actual_gain.min())
                    if span <= 1e-10:
                        quality = np.ones(len(actual_gain), dtype=np.float64)
                    else:
                        quality = (actual_gain - actual_gain.min()) / span
                    candidate_matrix = self._candidate_reliability_features(
                        data,
                        builder,
                        query,
                        candidates,
                        current_logit,
                        boundary_logit,
                        after_logits,
                    )
                    keep_count = min(int(self.config.actions_per_state), len(candidates))
                    mandatory = {
                        int(np.argmax(positive_gain)),
                        int(np.argmax(negative_gain)),
                        int(np.argmax([prior_probability[a.neighbor] for a in candidates])),
                        int(np.argmin([prior_probability[a.neighbor] for a in candidates])),
                    }
                    remaining = [idx for idx in range(len(candidates)) if idx not in mandatory]
                    if len(mandatory) < keep_count and remaining:
                        extra = rng.choice(
                            remaining,
                            size=min(keep_count - len(mandatory), len(remaining)),
                            replace=False,
                        )
                        mandatory.update(int(idx) for idx in np.atleast_1d(extra))
                    selected_actions = np.asarray(sorted(mandatory)[:keep_count], dtype=np.int64)
                    state_id = len(features) - 1
                    action_features.extend(candidate_matrix[selected_actions])
                    action_quality.extend(quality[selected_actions].tolist())
                    action_query_ids.extend([query] * len(selected_actions))
                    action_state_ids.extend([state_id] * len(selected_actions))
                    action_labels.extend([label] * len(selected_actions))

                behavior = (offset + step) % 3
                if behavior == 0:
                    chosen_idx = int(rng.integers(len(candidates)))
                elif behavior == 1:
                    chosen_idx = int(
                        np.argmax([prior_probability[action.neighbor] for action in candidates])
                    )
                else:
                    chosen_idx = int(np.argmax(np.abs(after_logits - current_logit)))
                state.add(candidates[chosen_idx], candidate_observations[chosen_idx])
                current_logit = float(after_logits[chosen_idx])

        if not labels:
            raise ValueError("No consensus selector training states were generated")
        return (
            np.asarray(features, dtype=np.float32),
            np.asarray(labels, dtype=np.int64),
            np.asarray(query_ids, dtype=np.int64),
            np.asarray(up_actual_rewards, dtype=np.float32),
            np.asarray(down_actual_rewards, dtype=np.float32),
            np.asarray(up_predicted_rewards, dtype=np.float32),
            np.asarray(down_predicted_rewards, dtype=np.float32),
            np.asarray(up_response_magnitudes, dtype=np.float32),
            np.asarray(down_response_magnitudes, dtype=np.float32),
            np.asarray(action_features, dtype=np.float32),
            np.asarray(action_quality, dtype=np.float32),
            np.asarray(action_query_ids, dtype=np.int64),
            np.asarray(action_state_ids, dtype=np.int64),
            np.asarray(action_labels, dtype=np.int64),
        )

    def fit(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        sample: QuerySample,
        prior_probability: np.ndarray,
        prior_logit: np.ndarray,
        boundary_logit: float,
        validation_sample: QuerySample | None = None,
    ) -> dict[str, float]:
        self.builder = builder
        self.prior_probability = np.asarray(prior_probability, dtype=np.float64)
        reference_mask = data.train_mask & data.labeled_mask
        self.signature_reference = np.sort(
            np.asarray(prior_logit[reference_mask], dtype=np.float64)
        )
        if self.signature_reference.size == 0:
            raise ValueError("No training prior logits for consensus signature")
        if validation_sample is None:
            unique_queries = np.asarray(sample.node_ids, dtype=np.int64)
            query_labels = data.y[unique_queries]
            fit_queries, valid_queries = train_test_split(
                unique_queries,
                test_size=0.2,
                random_state=self.seed,
                stratify=query_labels,
            )
            sample = QuerySample(fit_queries, np.ones(len(fit_queries), dtype=np.float32))
            validation_sample = QuerySample(
                valid_queries, np.ones(len(valid_queries), dtype=np.float32)
            )
        (
            matrix,
            target,
            groups,
            _,
            _,
            _,
            _,
            _,
            _,
            action_matrix,
            action_target,
            action_queries,
            action_states,
            action_labels,
        ) = self._collect_state_dataset(
            data,
            builder,
            evidence,
            sample,
            prior_probability,
            prior_logit,
            boundary_logit,
            seed_offset=0,
        )
        (
            valid_matrix,
            valid_target,
            valid_groups,
            valid_up_actual,
            valid_down_actual,
            valid_up_predicted,
            valid_down_predicted,
            valid_up_magnitude,
            valid_down_magnitude,
            valid_action_matrix,
            valid_action_target,
            valid_action_queries,
            valid_action_states,
            valid_action_labels,
        ) = self._collect_state_dataset(
            data,
            builder,
            evidence,
            validation_sample,
            prior_probability,
            prior_logit,
            boundary_logit,
            seed_offset=32452843,
        )
        fit_weight = self._query_class_balanced_weights(target, groups)
        self.model = self._new_model(self.seed + 1)
        self.model.fit(matrix, target, sample_weight=fit_weight)
        action_diagnostics: dict[str, float] = {}
        if self.config.consensus_action_calibration in {
            "relative_regret",
            "relative_regret_auto",
        }:
            if len(action_target) == 0 or len(valid_action_target) == 0:
                raise ValueError("No candidate reliability rows were generated")
            action_weight = self._query_class_balanced_weights(action_labels, action_queries)
            self.action_model.fit(action_matrix, action_target, sample_weight=action_weight)
            valid_action_prediction = self.action_model.predict(valid_action_matrix)
            selected_quality: list[float] = []
            selected_labels: list[int] = []
            oracle_hits: list[float] = []
            random_quality: list[float] = []
            for state_id in np.unique(valid_action_states):
                indices = np.flatnonzero(valid_action_states == state_id)
                chosen = indices[int(np.argmax(valid_action_prediction[indices]))]
                selected_quality.append(float(valid_action_target[chosen]))
                selected_labels.append(int(valid_action_labels[chosen]))
                oracle_hits.append(float(valid_action_target[chosen] >= 1.0 - 1e-6))
                random_quality.append(float(valid_action_target[indices].mean()))
            selected_quality_array = np.asarray(selected_quality)
            selected_label_array = np.asarray(selected_labels)
            oracle_hit_array = np.asarray(oracle_hits)
            random_quality_array = np.asarray(random_quality)

            def balanced(values):
                return float(
                    np.mean(
                        [
                            values[selected_label_array == label].mean()
                            for label in (0, 1)
                            if np.any(selected_label_array == label)
                        ]
                    )
                )

            action_diagnostics = {
                "action_training_rows": int(len(action_target)),
                "action_valid_rows": int(len(valid_action_target)),
                "valid_selected_relative_quality": balanced(selected_quality_array),
                "valid_random_relative_quality": balanced(random_quality_array),
                "valid_oracle_action_hit_rate": balanced(oracle_hit_array),
            }
            if self.config.consensus_action_calibration == "relative_regret_auto":
                self.action_calibration_active = bool(
                    action_diagnostics["valid_selected_relative_quality"]
                    > action_diagnostics["valid_random_relative_quality"] + 1e-3
                )
                action_diagnostics["action_calibration_active"] = float(
                    self.action_calibration_active
                )
        elif self.config.consensus_action_calibration != "analytic":
            raise ValueError(
                f"Unknown consensus_action_calibration: {self.config.consensus_action_calibration}"
            )
        valid_probability = self.model.predict_proba(valid_matrix)[:, 1]
        valid_weight = self._query_class_balanced_weights(valid_target, valid_groups)
        threshold_grid = np.linspace(0.01, 0.99, 99)
        legacy_best_accuracy = -float("inf")
        legacy_best_threshold = 0.5
        legacy_best_reward = -float("inf")
        for threshold in threshold_grid:
            choose_up = valid_probability >= threshold
            direction_accuracy = float(np.average(choose_up == valid_target, weights=valid_weight))
            reward = np.where(choose_up, valid_up_actual, valid_down_actual)
            direction_reward = float(np.average(reward, weights=valid_weight))
            if direction_accuracy > legacy_best_accuracy + 1e-10 or (
                abs(direction_accuracy - legacy_best_accuracy) <= 1e-10
                and direction_reward > legacy_best_reward
            ):
                legacy_best_accuracy = direction_accuracy
                legacy_best_reward = direction_reward
                legacy_best_threshold = float(threshold)

        # Direction is a path-level latent variable, so a threshold that wins
        # aggregate 0-1 accuracy can still let high-magnitude errors dominate
        # one class. Select it by the worst class-conditional transported
        # response on validation data instead.
        best_worst_progress = -float("inf")
        best_balanced_progress = -float("inf")
        best_direction_accuracy = -float("inf")
        best_direction_reward = -float("inf")
        best_direction_threshold = 0.5
        best_fraud_progress = -float("inf")
        best_normal_progress = -float("inf")
        threshold_curve: list[dict[str, float]] = []
        label_sign = 2.0 * valid_target.astype(np.float64) - 1.0
        _, valid_group_inverse, valid_group_counts = np.unique(
            valid_groups, return_inverse=True, return_counts=True
        )
        valid_group_labels = (
            np.bincount(valid_group_inverse, weights=valid_target) / valid_group_counts >= 0.5
        ).astype(np.int64)
        for threshold in threshold_grid:
            choose_up = valid_probability >= threshold
            belief = self._center_probability(valid_probability, float(threshold))
            centered = 2.0 * belief - 1.0
            coefficient = np.sign(centered) * np.abs(centered) ** float(
                self.config.transport_confidence_power
            )
            coefficient[np.abs(centered) < float(self.config.transport_confidence_floor)] = 0.0
            magnitude = np.where(choose_up, valid_up_magnitude, valid_down_magnitude)
            signed_response = label_sign * coefficient * magnitude
            class_progress = []
            for label in (0, 1):
                take = valid_target == label
                class_progress.append(
                    float(np.average(signed_response[take], weights=valid_weight[take]))
                )
            normal_progress, fraud_progress = class_progress
            query_progress = (
                np.bincount(valid_group_inverse, weights=signed_response) / valid_group_counts
            )
            class_standard_errors = []
            for label in (0, 1):
                class_values = query_progress[valid_group_labels == label]
                standard_error = (
                    float(class_values.std(ddof=1) / np.sqrt(len(class_values)))
                    if len(class_values) > 1
                    else float("inf")
                )
                class_standard_errors.append(standard_error)
            normal_standard_error, fraud_standard_error = class_standard_errors
            worst_progress = min(fraud_progress, normal_progress)
            balanced_progress = 0.5 * (fraud_progress + normal_progress)
            direction_accuracy = float(np.average(choose_up == valid_target, weights=valid_weight))
            reward = np.where(choose_up, valid_up_actual, valid_down_actual)
            direction_reward = float(np.average(reward, weights=valid_weight))
            threshold_curve.append(
                {
                    "threshold": float(threshold),
                    "direction_accuracy": direction_accuracy,
                    "fraud_progress": fraud_progress,
                    "normal_progress": normal_progress,
                    "fraud_standard_error": fraud_standard_error,
                    "normal_standard_error": normal_standard_error,
                    "worst_progress": worst_progress,
                    "worst_one_se_lower_bound": min(
                        fraud_progress - fraud_standard_error,
                        normal_progress - normal_standard_error,
                    ),
                }
            )
            objective = (
                worst_progress,
                balanced_progress,
                direction_accuracy,
                direction_reward,
            )
            incumbent = (
                best_worst_progress,
                best_balanced_progress,
                best_direction_accuracy,
                best_direction_reward,
            )
            if objective > incumbent:
                best_worst_progress = worst_progress
                best_balanced_progress = balanced_progress
                best_direction_accuracy = direction_accuracy
                best_direction_reward = direction_reward
                best_direction_threshold = float(threshold)
                best_fraud_progress = fraud_progress
                best_normal_progress = normal_progress
        robust_transport_threshold = best_direction_threshold
        # Keep the learned threshold for action direction, but require a
        # conservative high-confidence anchor when converting model scores
        # into signed evidence. This prevents a low validation threshold from
        # flipping a large response on a shifted test slice.
        self.direction_threshold = legacy_best_threshold
        self.transport_threshold = max(
            self.direction_threshold,
            float(self.config.transport_threshold_floor),
        )

        selected_choose_up = valid_probability >= self.direction_threshold
        selected_belief = self._center_probability(valid_probability, self.transport_threshold)
        selected_centered = 2.0 * selected_belief - 1.0
        selected_coefficient = np.sign(selected_centered) * np.abs(selected_centered) ** float(
            self.config.transport_confidence_power
        )
        selected_coefficient[
            np.abs(selected_centered) < float(self.config.transport_confidence_floor)
        ] = 0.0
        selected_magnitude = np.where(selected_choose_up, valid_up_magnitude, valid_down_magnitude)
        selected_signed_response = label_sign * selected_coefficient * selected_magnitude
        selected_class_progress = {
            label: float(
                np.average(
                    selected_signed_response[valid_target == label],
                    weights=valid_weight[valid_target == label],
                )
            )
            for label in (0, 1)
        }
        best_fraud_progress = selected_class_progress[1]
        best_normal_progress = selected_class_progress[0]
        best_worst_progress = min(best_fraud_progress, best_normal_progress)
        best_balanced_progress = 0.5 * (best_fraud_progress + best_normal_progress)

        best_objective = -float("inf")
        best_coverage = -float("inf")
        best_down = self.direction_threshold
        best_up = self.direction_threshold
        for down_threshold in threshold_grid:
            if down_threshold > self.direction_threshold:
                continue
            for up_threshold in threshold_grid:
                if up_threshold < self.direction_threshold:
                    continue
                choose_down = (valid_probability <= down_threshold) & (valid_down_predicted > 0.0)
                choose_up = (valid_probability >= up_threshold) & (valid_up_predicted > 0.0)
                reward = np.zeros(len(valid_target), dtype=np.float64)
                reward[choose_down] = valid_down_actual[choose_down]
                reward[choose_up] = valid_up_actual[choose_up]
                objective = float(np.average(reward, weights=valid_weight))
                coverage = float(np.average(choose_down | choose_up, weights=valid_weight))
                if objective > best_objective + 1e-10 or (
                    abs(objective - best_objective) <= 1e-10 and coverage > best_coverage
                ):
                    best_objective = objective
                    best_coverage = coverage
                    best_down = float(down_threshold)
                    best_up = float(up_threshold)
        self.down_threshold = best_down
        self.up_threshold = best_up
        valid_prediction = valid_probability >= self.direction_threshold
        acted = (valid_probability <= self.down_threshold) | (
            valid_probability >= self.up_threshold
        )
        acted_correct = ((valid_probability >= self.up_threshold) & (valid_target == 1)) | (
            (valid_probability <= self.down_threshold) & (valid_target == 0)
        )
        self.training_rows = len(target)
        return {
            "training_rows": self.training_rows,
            "training_queries": int(len(np.unique(groups))),
            "signature_dim": int(matrix.shape[1]),
            "valid_rows": int(len(valid_target)),
            "valid_queries": int(len(np.unique(valid_groups))),
            "valid_roc_auc": (
                float(roc_auc_score(valid_target, valid_probability))
                if np.unique(valid_target).size > 1
                else float("nan")
            ),
            "valid_balanced_accuracy": float(
                balanced_accuracy_score(valid_target, valid_prediction)
            ),
            "valid_query_balanced_direction_accuracy": legacy_best_accuracy,
            "valid_direction_boundary_reward": legacy_best_reward,
            "direction_threshold": self.direction_threshold,
            "transport_threshold": self.transport_threshold,
            "robust_transport_threshold": robust_transport_threshold,
            "transport_threshold_floor": float(self.config.transport_threshold_floor),
            "threshold_selection_objective": "legacy_accuracy_with_transport_floor",
            "legacy_accuracy_threshold": legacy_best_threshold,
            "legacy_best_direction_accuracy": legacy_best_accuracy,
            "legacy_best_direction_reward": legacy_best_reward,
            "valid_transport_fraud_signed_progress": best_fraud_progress,
            "valid_transport_normal_signed_progress": best_normal_progress,
            "valid_transport_worst_class_progress": best_worst_progress,
            "valid_transport_balanced_progress": best_balanced_progress,
            "transport_threshold_curve": threshold_curve,
            "down_threshold": self.down_threshold,
            "up_threshold": self.up_threshold,
            "valid_selective_coverage": best_coverage,
            "valid_selective_boundary_reward": best_objective,
            "valid_selective_direction_accuracy": (
                float(np.average(acted_correct[acted], weights=valid_weight[acted]))
                if acted.any()
                else float("nan")
            ),
            "valid_fraud_belief_mean": float(valid_probability[valid_target == 1].mean()),
            "valid_normal_belief_mean": float(valid_probability[valid_target == 0].mean()),
            "effective_fraud_weight_fraction": float(
                fit_weight[target == 1].sum() / fit_weight.sum()
            ),
            **action_diagnostics,
        }

    def score_actions(
        self,
        data: GraphData,
        candidates: list[Action],
        current_logit: float,
        boundary_logit: float,
        after_logits: np.ndarray,
        allow_stop: bool = True,
        query: int | None = None,
        objective_override: str | None = None,
    ) -> tuple[float, np.ndarray]:
        """Return the centered fraud belief and one utility per candidate in input order.

        Section 4.1 scores each proposed response under both hypothetical labels.
        The fixed-budget policy selects a maximum even if every utility is negative.
        """
        signature = self.response_signature(
            data, candidates, current_logit, boundary_logit, after_logits
        )
        raw_probability = float(self.model.predict_proba(signature.reshape(1, -1))[0, 1])
        fraud_belief = float(self._center_probability(raw_probability, self.transport_threshold))
        positive_before = boundary_ranking_loss(1, current_logit, boundary_logit)
        negative_before = boundary_ranking_loss(0, current_logit, boundary_logit)
        positive_gain = np.asarray(
            [
                positive_before - boundary_ranking_loss(1, float(after), boundary_logit)
                for after in after_logits
            ],
            dtype=np.float32,
        )
        negative_gain = np.asarray(
            [
                negative_before - boundary_ranking_loss(0, float(after), boundary_logit)
                for after in after_logits
            ],
            dtype=np.float32,
        )
        objective = objective_override or self.config.consensus_action_objective
        if objective == "directional":
            if not allow_stop:
                utility = (
                    positive_gain if raw_probability >= self.direction_threshold else negative_gain
                ) - self.config.query_cost
            elif raw_probability >= self.up_threshold:
                utility = positive_gain - self.config.query_cost
            elif raw_probability <= self.down_threshold:
                utility = negative_gain - self.config.query_cost
            else:
                utility = np.full(len(after_logits), -1.0, dtype=np.float32)
        elif objective in {"regret_balanced", "expected_regret"}:
            if allow_stop and self.down_threshold < raw_probability < self.up_threshold:
                utility = np.full(len(after_logits), -1.0, dtype=np.float32)
            else:
                positive_regret = float(np.max(positive_gain)) - positive_gain
                negative_regret = float(np.max(negative_gain)) - negative_gain
                expected_regret = (
                    fraud_belief * positive_regret + (1.0 - fraud_belief) * negative_regret
                )
                worst_regret = np.maximum(positive_regret, negative_regret)
                robust_weight = (
                    0.0
                    if objective == "expected_regret"
                    else float(np.clip(self.config.consensus_regret_weight, 0.0, 1.0))
                )
                # This offset and the query cost are shared across the frontier.
                # Maximizing utility therefore minimizes J before calibration.
                best_expected_gain = fraud_belief * float(np.max(positive_gain)) + (
                    1.0 - fraud_belief
                ) * float(np.max(negative_gain))
                utility = best_expected_gain - (
                    (1.0 - robust_weight) * expected_regret
                    + robust_weight * worst_regret
                    + self.config.query_cost
                )
        else:
            raise ValueError(
                f"Unknown consensus_action_objective: {self.config.consensus_action_objective}"
            )
        if (
            self.config.consensus_action_calibration
            in {
                "relative_regret",
                "relative_regret_auto",
            }
            and self.action_calibration_active
        ):
            if self.builder is None:
                raise RuntimeError("candidate reliability model is not fitted")
            if query is None:
                raise ValueError("relative-regret action calibration requires query id")
            action_features = self._candidate_reliability_features(
                data,
                self.builder,
                int(query),
                candidates,
                current_logit,
                boundary_logit,
                after_logits,
            )
            reliability = self.action_model.predict(action_features)
            # Normalize -J and learned quality separately within this decision.
            # A constant vector carries no information about the action order.
            utility_span = float(utility.max() - utility.min())
            reliability_span = float(reliability.max() - reliability.min())
            utility_normalized = (
                (utility - utility.min()) / utility_span
                if utility_span > 1e-10
                else np.zeros_like(utility)
            )
            reliability_normalized = (
                (reliability - reliability.min()) / reliability_span
                if reliability_span > 1e-10
                else np.zeros_like(reliability)
            )
            weight = float(np.clip(self.config.consensus_action_reliability_weight, 0.0, 1.0))
            utility = (1.0 - weight) * utility_normalized + weight * reliability_normalized
        return fraud_belief, utility.astype(np.float32)


class PolicyRunner:
    def __init__(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        prior_probability: np.ndarray,
        prior_logit: np.ndarray,
        boundary_logit: float,
        config: NavigatorConfig,
        value_model: DecisionValueModel | None,
        boundary_value_model: BoundaryCoreValueModel | None = None,
        consensus_selector: CounterfactualConsensusSelector | None = None,
        seed: int = 42,
    ):
        self.data = data
        self.builder = builder
        self.evidence = evidence
        self.prior_probability = prior_probability
        self.prior_logit = prior_logit
        self.boundary_logit = boundary_logit
        self.config = config
        self.value_model = value_model
        self.boundary_value_model = boundary_value_model
        self.consensus_selector = consensus_selector
        self.seed = seed

    def run(self, query: int, policy: str) -> EvidenceTrajectory:
        # Common random numbers expose every policy to the same first-step
        # frontier. Later frontiers differ only when the selected paths differ.
        rng = np.random.default_rng(self.seed + query * 1009)
        state = TraversalState.start(query)
        current_logit = float(self.prior_logit[query])
        raw_current_logit = current_logit
        trajectory = EvidenceTrajectory(
            query=query,
            policy=policy,
            prior_logit=current_logit,
            final_logit=current_logit,
            boundary_logit=self.boundary_logit,
        )

        for step in range(1, self.config.max_steps + 1):
            candidates = self.builder.candidates(state, self.config.max_candidates, rng)
            if not candidates:
                trajectory.stop_reason = "no_candidate"
                break
            summary = self.builder.summarize(state.observations)
            predicted_value = np.zeros(len(candidates), dtype=np.float32)
            predicted_mean = np.zeros(len(candidates), dtype=np.float32)
            predicted_uncertainty = np.zeros(len(candidates), dtype=np.float32)
            candidate_redundancy = np.zeros(len(candidates), dtype=np.float32)
            oracle_regret = float("nan")
            state_fraud_belief = float("nan")
            candidate_observations: list[np.ndarray] | None = None
            candidate_logits: np.ndarray | None = None

            if policy == "random":
                chosen_idx = int(rng.integers(len(candidates)))
            elif policy == "bfs":
                chosen_idx = min(
                    range(len(candidates)),
                    key=lambda i: (candidates[i].hop, candidates[i].action_id),
                )
            elif policy == "dfs":
                chosen_idx = max(
                    range(len(candidates)),
                    key=lambda i: (candidates[i].hop, -candidates[i].action_id),
                )
            elif policy == "risk_greedy":
                chosen_idx = int(
                    np.argmax([self.prior_probability[a.neighbor] for a in candidates])
                )
            elif policy == "max_response":
                # A label-free, same-budget response magnitude control.  It
                # uses the exact candidate posterior responses already
                # evaluated by the evidence encoder and introduces no learned
                # action-value head.
                candidate_observations = [
                    self.builder.observe(query, action) for action in candidates
                ]
                candidate_summaries = np.stack(
                    [
                        self.builder.summarize(state.observations + [observation])
                        for observation in candidate_observations
                    ]
                )
                candidate_sequences = np.stack(
                    [
                        self.builder.pad_sequence(
                            state.observations + [observation], self.evidence.config.rollout_steps
                        )
                        for observation in candidate_observations
                    ]
                )
                candidate_logits = self.evidence.predict_batch(
                    np.repeat(self.data.x[query][None, :], len(candidates), axis=0),
                    candidate_summaries,
                    np.full(len(candidates), self.prior_logit[query], dtype=np.float32),
                    candidate_sequences,
                )
                chosen_idx = int(np.argmax(np.abs(candidate_logits - current_logit)))
            elif policy in {
                "decision_value",
                "decision_value_fixed",
                "boundary_core",
                "boundary_core_fixed",
                "consensus_action",
                "consensus_action_fixed",
                "consensus_transport",
                "consensus_transport_fixed",
                "consensus_expected",
                "consensus_expected_fixed",
                "consensus_regret",
                "consensus_regret_fixed",
            }:
                candidate_observations = [
                    self.builder.observe(query, action) for action in candidates
                ]
                candidate_redundancy = np.asarray(
                    [
                        observation_redundancy(observation, state.observations)
                        for observation in candidate_observations
                    ],
                    dtype=np.float32,
                )
                candidate_summaries = np.stack(
                    [
                        self.builder.summarize(state.observations + [observation])
                        for observation in candidate_observations
                    ]
                )
                candidate_sequences = np.stack(
                    [
                        self.builder.pad_sequence(
                            state.observations + [observation], self.evidence.config.rollout_steps
                        )
                        for observation in candidate_observations
                    ]
                )
                candidate_logits = self.evidence.predict_batch(
                    np.repeat(self.data.x[query][None, :], len(candidates), axis=0),
                    candidate_summaries,
                    np.full(len(candidates), self.prior_logit[query], dtype=np.float32),
                    candidate_sequences,
                )
                if is_consensus_policy(policy):
                    if self.consensus_selector is None:
                        raise RuntimeError("consensus policy requires a fitted consensus selector")
                    # The gate changes the transported ledger response. Both fixed
                    # policies still choose from the same raw response state.
                    selector_current = (
                        raw_current_logit if is_transport_policy(policy) else current_logit
                    )
                    state_fraud_belief, predicted_value = self.consensus_selector.score_actions(
                        self.data,
                        candidates,
                        selector_current,
                        self.boundary_logit,
                        candidate_logits,
                        allow_stop=policy
                        in {
                            "consensus_action",
                            "consensus_transport",
                        },
                        objective_override=(
                            "expected_regret"
                            if policy.startswith("consensus_expected")
                            else "regret_balanced"
                            if policy.startswith("consensus_regret")
                            else None
                        ),
                        **(
                            {"query": query}
                            if self.config.consensus_action_calibration
                            in {"relative_regret", "relative_regret_auto"}
                            else {}
                        ),
                    )
                    trajectory.last_state_fraud_belief = state_fraud_belief
                    trajectory.last_stop_value = float(np.max(predicted_value))
                    predicted_mean = predicted_value.copy()
                else:
                    nav_features = np.stack(
                        [
                            self.builder.navigation_features(
                                query,
                                action,
                                summary,
                                current_logit,
                                self.boundary_logit,
                                float(candidate_logits[idx]),
                                (
                                    float(candidate_redundancy[idx])
                                    if policy.startswith("boundary_core")
                                    else 0.0
                                ),
                            )
                            for idx, action in enumerate(candidates)
                        ]
                    )
                if policy.startswith("boundary_core"):
                    if self.boundary_value_model is None:
                        raise RuntimeError(
                            "boundary_core policy requires a fitted boundary-core value model"
                        )
                    (
                        predicted_mean,
                        predicted_uncertainty,
                        predicted_value,
                    ) = self.boundary_value_model.predict_distribution(nav_features)
                elif policy.startswith("decision_value"):
                    if self.value_model is None:
                        raise RuntimeError("decision_value policy requires a fitted value model")
                    predicted_value = self.value_model.predict(nav_features)
                    predicted_mean = predicted_value.copy()
                chosen_idx = int(np.argmax(predicted_value))
                if policy.startswith("decision_value"):
                    risk_idx = int(
                        np.argmax([self.prior_probability[a.neighbor] for a in candidates])
                    )
                    if self.config.risk_fallback and (
                        predicted_value[chosen_idx]
                        < predicted_value[risk_idx] + self.config.risk_fallback_margin
                    ):
                        chosen_idx = risk_idx
                adaptive = policy in {
                    "decision_value",
                    "boundary_core",
                    "consensus_action",
                    "consensus_transport",
                }
                can_stop = (
                    policy
                    in {
                        "consensus_action",
                        "consensus_transport",
                    }
                    or step > 1
                )
                if (
                    adaptive
                    and can_stop
                    and float(predicted_value[chosen_idx]) <= self.config.min_value
                ):
                    trajectory.stop_reason = "stop_action"
                    break

                diagnostic_logits = candidate_logits
                if is_transport_policy(policy):
                    coefficient = confidence_polarity(
                        state_fraud_belief,
                        self.config.transport_confidence_power,
                        self.config.transport_confidence_floor,
                    )
                    diagnostic_logits = current_logit + np.asarray(
                        [
                            transport_increment(
                                float(raw_after - raw_current_logit),
                                coefficient,
                                self.config.transport_update_mode,
                                self.config.transport_up_scale,
                                self.config.transport_down_scale,
                                self.config.transport_response_gate,
                                self.config.transport_response_slope,
                                self.config.transport_response_floor,
                                self.config.transport_conflict_scale,
                            )[0]
                            for raw_after in candidate_logits
                        ],
                        dtype=np.float32,
                    )
                label = int(self.data.y[query])
                immediate_rewards = np.asarray(
                    [
                        boundary_ranking_loss(label, current_logit, self.boundary_logit)
                        - boundary_ranking_loss(label, float(after), self.boundary_logit)
                        - self.config.query_cost
                        - (
                            self.config.redundancy_weight * float(candidate_redundancy[idx])
                            if policy.startswith("boundary_core")
                            else 0.0
                        )
                        for idx, after in enumerate(diagnostic_logits)
                    ],
                    dtype=np.float32,
                )
                oracle_regret = float(np.max(immediate_rewards) - immediate_rewards[chosen_idx])
            else:
                raise ValueError(f"Unknown policy: {policy}")

            chosen = candidates[chosen_idx]
            observation = (
                candidate_observations[chosen_idx]
                if candidate_observations is not None
                else self.builder.observe(query, chosen)
            )
            new_summary = self.builder.summarize(state.observations + [observation])
            new_sequence = self.builder.pad_sequence(
                state.observations + [observation], self.evidence.config.rollout_steps
            )
            raw_after_logit = (
                float(candidate_logits[chosen_idx])
                if candidate_logits is not None
                else self.evidence.posterior(
                    self.data.x[query], new_summary, self.prior_logit[query], new_sequence
                )
            )
            transport_coefficient = float("nan")
            response_gate = float("nan")
            direction_scale = float("nan")
            if is_transport_policy(policy):
                transport_coefficient = confidence_polarity(
                    state_fraud_belief,
                    self.config.transport_confidence_power,
                    self.config.transport_confidence_floor,
                )
                increment, response_gate, direction_scale = transport_increment(
                    raw_after_logit - raw_current_logit,
                    transport_coefficient,
                    self.config.transport_update_mode,
                    self.config.transport_up_scale,
                    self.config.transport_down_scale,
                    self.config.transport_response_gate,
                    self.config.transport_response_slope,
                    self.config.transport_response_floor,
                    self.config.transport_conflict_scale,
                )
                after_logit = current_logit + increment
            else:
                after_logit = raw_after_logit
            ledger_step = LedgerStep(
                step=step,
                action=chosen,
                observation=observation,
                posterior_before=current_logit,
                posterior_after=after_logit,
                evidence_increment=after_logit - current_logit,
                entropy_reduction=binary_entropy_from_logit(current_logit)
                - binary_entropy_from_logit(after_logit),
                predicted_value=float(predicted_value[chosen_idx]),
                acquisition_cost=self.config.query_cost,
                predicted_mean=float(predicted_mean[chosen_idx]),
                predicted_uncertainty=float(predicted_uncertainty[chosen_idx]),
                redundancy=float(candidate_redundancy[chosen_idx]),
                oracle_immediate_regret=oracle_regret,
                state_fraud_belief=state_fraud_belief,
                raw_posterior_before=raw_current_logit,
                raw_posterior_after=raw_after_logit,
                transport_coefficient=transport_coefficient,
                transport_response_gate=response_gate,
                transport_direction_scale=direction_scale,
                transport_update_mode=self.config.transport_update_mode,
                transport_conflict_scale=self.config.transport_conflict_scale,
                transport_up_scale=self.config.transport_up_scale,
                transport_down_scale=self.config.transport_down_scale,
            )
            trajectory.ledger.append(ledger_step)
            state.add(chosen, observation)
            current_logit = after_logit
            raw_current_logit = raw_after_logit
            trajectory.final_logit = current_logit
        return trajectory


def trajectories_summary(
    data: GraphData, trajectories: list[EvidenceTrajectory]
) -> dict[str, float]:
    if not trajectories:
        return {
            "queried_nodes": 0,
            "mean_steps": 0.0,
            "mean_signed_evidence_progress": 0.0,
            "mean_entropy_reduction": 0.0,
            "mean_cost": 0.0,
            "queried_positives": 0,
            "fraud_mean_signed_progress": float("nan"),
            "normal_mean_signed_progress": float("nan"),
            "mean_redundancy": float("nan"),
            "mean_value_uncertainty": float("nan"),
            "mean_oracle_immediate_regret": float("nan"),
            "zero_step_rate": float("nan"),
            "stop_action_rate": float("nan"),
            "fraud_belief_mean": float("nan"),
            "normal_belief_mean": float("nan"),
            "belief_balanced_accuracy": float("nan"),
        }
    signed = [
        trajectory.signed_progress(int(data.y[trajectory.query])) for trajectory in trajectories
    ]
    labels = np.asarray([int(data.y[trajectory.query]) for trajectory in trajectories])
    signed_array = np.asarray(signed, dtype=np.float64)
    entropy = [
        binary_entropy_from_logit(trajectory.prior_logit)
        - binary_entropy_from_logit(trajectory.final_logit)
        for trajectory in trajectories
    ]
    ledger = [step for trajectory in trajectories for step in trajectory.ledger]
    finite_regret = [
        step.oracle_immediate_regret for step in ledger if np.isfinite(step.oracle_immediate_regret)
    ]
    belief = np.asarray(
        [trajectory.last_state_fraud_belief for trajectory in trajectories],
        dtype=np.float64,
    )
    finite_belief = np.isfinite(belief)
    return {
        "queried_nodes": len(trajectories),
        "mean_steps": float(np.mean([len(item.ledger) for item in trajectories])),
        "mean_signed_evidence_progress": float(np.mean(signed)),
        "positive_signed_progress_rate": float(np.mean(np.asarray(signed) > 0.0)),
        "mean_entropy_reduction": float(np.mean(entropy)),
        "mean_cost": float(np.mean([item.cost for item in trajectories])),
        "queried_positives": int((labels == 1).sum()),
        "fraud_mean_signed_progress": (
            float(signed_array[labels == 1].mean()) if (labels == 1).any() else float("nan")
        ),
        "normal_mean_signed_progress": (
            float(signed_array[labels == 0].mean()) if (labels == 0).any() else float("nan")
        ),
        "balanced_mean_signed_progress": (
            float(0.5 * (signed_array[labels == 1].mean() + signed_array[labels == 0].mean()))
            if (labels == 1).any() and (labels == 0).any()
            else float("nan")
        ),
        "mean_redundancy": (
            float(np.mean([step.redundancy for step in ledger])) if ledger else float("nan")
        ),
        "mean_value_uncertainty": (
            float(np.mean([step.predicted_uncertainty for step in ledger]))
            if ledger
            else float("nan")
        ),
        "mean_oracle_immediate_regret": (
            float(np.mean(finite_regret)) if finite_regret else float("nan")
        ),
        "zero_step_rate": float(
            np.mean([len(trajectory.ledger) == 0 for trajectory in trajectories])
        ),
        "stop_action_rate": float(
            np.mean([trajectory.stop_reason == "stop_action" for trajectory in trajectories])
        ),
        "fraud_belief_mean": (
            float(belief[finite_belief & (labels == 1)].mean())
            if (finite_belief & (labels == 1)).any()
            else float("nan")
        ),
        "normal_belief_mean": (
            float(belief[finite_belief & (labels == 0)].mean())
            if (finite_belief & (labels == 0)).any()
            else float("nan")
        ),
        "belief_balanced_accuracy": (
            float(balanced_accuracy_score(labels[finite_belief], belief[finite_belief] >= 0.5))
            if finite_belief.any() and np.unique(labels[finite_belief]).size > 1
            else float("nan")
        ),
    }
