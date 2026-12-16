from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CoreConfig
from .data import GraphData
from .evidence import EvidencePosteriorModel
from .navigator import (
    EvidenceTrajectory,
    LedgerStep,
    is_transport_policy,
    transport_increment,
)
from .representation import EvidenceFeatureBuilder


@dataclass
class CoreResult:
    query: int
    sufficient: bool
    evidence_required: bool
    full_size: int
    core_indices: list[int]
    noncore_indices: list[int]
    full_logit: float
    core_logit: float
    without_core_logit: float
    boundary_logit: float
    paper_fallback: bool = False

    @property
    def core_size(self) -> int:
        return len(self.core_indices)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "paper_fallback": self.paper_fallback,
            "sufficient": self.sufficient,
            "evidence_required": self.evidence_required,
            "full_size": self.full_size,
            "core_size": self.core_size,
            "core_indices": self.core_indices,
            "noncore_indices": self.noncore_indices,
            "full_logit": self.full_logit,
            "core_logit": self.core_logit,
            "without_core_logit": self.without_core_logit,
            "boundary_logit": self.boundary_logit,
            "noncore_removal_delta": abs(self.full_logit - self.core_logit),
            "core_removal_delta": abs(self.full_logit - self.without_core_logit),
        }


class MinimalSufficientCoreExtractor:
    """Greedy counterfactual deletion under decision, margin, and connectivity constraints."""

    def __init__(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        prior_logit: np.ndarray,
        config: CoreConfig,
    ):
        self.data = data
        self.builder = builder
        self.evidence = evidence
        self.prior_logit = prior_logit
        self.config = config

    @staticmethod
    def _connected_indices(query: int, ledger: list[LedgerStep], indices: list[int]) -> list[int]:
        selected = set(indices)
        reachable = {query}
        connected: list[int] = []
        changed = True
        while changed:
            changed = False
            for idx, step in enumerate(ledger):
                if idx not in selected or idx in connected:
                    continue
                if step.action.source in reachable:
                    connected.append(idx)
                    reachable.add(step.action.neighbor)
                    changed = True
        return sorted(connected)

    def posterior_for_indices(self, trajectory: EvidenceTrajectory, indices: list[int]) -> float:
        """Replay the reachable subsequence in acquisition order.

        Deleting an action changes the prefix seen by later actions. Recompute
        their responses while keeping the recorded transport coefficients.
        """
        connected = self._connected_indices(trajectory.query, trajectory.ledger, indices)
        observations: list[np.ndarray] = []
        prior = float(self.prior_logit[trajectory.query])
        if is_transport_policy(trajectory.policy):
            raw_current = prior
            transported = prior
            for idx in connected:
                observations.append(trajectory.ledger[idx].observation)
                summary = self.builder.summarize(observations)
                sequence = self.builder.pad_sequence(
                    observations, self.evidence.config.rollout_steps
                )
                raw_after = self.evidence.posterior(
                    self.data.x[trajectory.query], summary, prior, sequence
                )
                coefficient = trajectory.ledger[idx].transport_coefficient
                if not np.isfinite(coefficient):
                    raise ValueError(
                        "Transport trajectory is missing its acquisition-time coefficient"
                    )
                step = trajectory.ledger[idx]
                if step.transport_update_mode == "polarity":
                    response_gate = step.transport_response_gate
                    if not np.isfinite(response_gate):
                        response_gate = 1.0
                    direction_scale = step.transport_direction_scale
                    if not np.isfinite(direction_scale):
                        direction_scale = 1.0
                    increment = (
                        float(coefficient)
                        * abs(raw_after - raw_current)
                        * float(response_gate)
                        * float(direction_scale)
                    )
                else:
                    increment, _, _ = transport_increment(
                        raw_after - raw_current,
                        coefficient,
                        step.transport_update_mode,
                        step.transport_up_scale,
                        step.transport_down_scale,
                        "none",
                        conflict_scale=step.transport_conflict_scale,
                    )
                transported += increment
                raw_current = raw_after
            return transported

        observations = [trajectory.ledger[idx].observation for idx in connected]
        summary = self.builder.summarize(observations)
        sequence = self.builder.pad_sequence(observations, self.evidence.config.rollout_steps)
        return self.evidence.posterior(self.data.x[trajectory.query], summary, prior, sequence)

    def extract(self, trajectory: EvidenceTrajectory) -> CoreResult:
        """Apply Algorithm 1 to one ledger using the prior-space boundary.

        Sufficiency refers to the full ledger. A sufficient ledger can reduce to
        an empty set if the prior already preserves the decision and margin.
        """
        size = len(trajectory.ledger)
        all_indices = list(range(size))
        if size == 0:
            return CoreResult(
                query=trajectory.query,
                paper_fallback=self.config.paper_fallback,
                sufficient=False,
                evidence_required=False,
                full_size=0,
                core_indices=[],
                noncore_indices=[],
                full_logit=trajectory.prior_logit,
                core_logit=trajectory.prior_logit,
                without_core_logit=trajectory.prior_logit,
                boundary_logit=trajectory.boundary_logit,
            )

        full_logit = self.posterior_for_indices(trajectory, all_indices)
        decision = full_logit >= trajectory.boundary_logit
        full_margin = abs(full_logit - trajectory.boundary_logit)
        sufficient = full_margin >= self.config.confidence_margin
        prior_same_decision = (trajectory.prior_logit >= trajectory.boundary_logit) == decision
        prior_has_margin = (
            abs(trajectory.prior_logit - trajectory.boundary_logit) >= self.config.confidence_margin
        )
        evidence_required = not (prior_same_decision and prior_has_margin)
        # Algorithm 1 routes a failed ledger entirely through residual transport.
        selected = all_indices.copy() if sufficient or not self.config.paper_fallback else []

        if sufficient:
            # Fix the order once. Replay each trial against the surviving ledger.
            removal_order = sorted(
                all_indices,
                key=lambda idx: abs(trajectory.ledger[idx].evidence_increment),
            )
            for remove_idx in removal_order:
                candidate = [idx for idx in selected if idx != remove_idx]
                if (
                    self._connected_indices(trajectory.query, trajectory.ledger, candidate)
                    != candidate
                ):
                    continue
                candidate_logit = self.posterior_for_indices(trajectory, candidate)
                same_decision = (candidate_logit >= trajectory.boundary_logit) == decision
                enough_margin = (
                    abs(candidate_logit - trajectory.boundary_logit)
                    >= self.config.confidence_margin
                )
                if same_decision and enough_margin:
                    selected = candidate

        noncore = [idx for idx in all_indices if idx not in selected]
        core_logit = self.posterior_for_indices(trajectory, selected)
        without_core = self.posterior_for_indices(trajectory, noncore)
        return CoreResult(
            query=trajectory.query,
            paper_fallback=self.config.paper_fallback,
            sufficient=sufficient,
            evidence_required=evidence_required,
            full_size=size,
            core_indices=selected,
            noncore_indices=noncore,
            full_logit=full_logit,
            core_logit=core_logit,
            without_core_logit=without_core,
            boundary_logit=trajectory.boundary_logit,
        )


def evaluate_cores(
    extractor: MinimalSufficientCoreExtractor,
    trajectories: list[EvidenceTrajectory],
    random_trajectories: dict[int, EvidenceTrajectory] | None = None,
) -> tuple[dict[str, float], list[CoreResult]]:
    results = [extractor.extract(trajectory) for trajectory in trajectories]
    nonempty = [result for result in results if result.full_size > 0]
    sufficient = [result for result in nonempty if result.sufficient]
    nontrivial = [
        result for result in sufficient if result.evidence_required and result.core_size > 0
    ]
    metrics = {
        "trajectory_count": len(results),
        "nonempty_count": len(nonempty),
        "sufficient_count": len(sufficient),
        "sufficient_rate": float(len(sufficient) / max(len(nonempty), 1)),
        "prior_sufficient_count": int(sum(not result.evidence_required for result in sufficient)),
        "nontrivial_core_count": len(nontrivial),
        "nontrivial_core_rate": float(len(nontrivial) / max(len(nonempty), 1)),
        "mean_full_size": float(np.mean([r.full_size for r in nonempty])) if nonempty else 0.0,
        "mean_core_size": float(np.mean([r.core_size for r in nontrivial])) if nontrivial else 0.0,
        "mean_core_fraction": float(np.mean([r.core_size / r.full_size for r in nontrivial]))
        if nontrivial
        else 0.0,
        "mean_noncore_removal_delta": (
            float(np.mean([abs(r.full_logit - r.core_logit) for r in nontrivial]))
            if nontrivial
            else float("nan")
        ),
        "mean_core_removal_delta": (
            float(np.mean([abs(r.full_logit - r.without_core_logit) for r in nontrivial]))
            if nontrivial
            else float("nan")
        ),
    }

    trajectory_by_query = {trajectory.query: trajectory for trajectory in trajectories}
    random_deltas: list[float] = []
    if random_trajectories:
        for result in nontrivial:
            proposed_trajectory = trajectory_by_query[result.query]
            random_trajectory = random_trajectories.get(result.query)
            if random_trajectory is None or not random_trajectory.ledger:
                continue
            # A raw random posterior is not a valid counterfactual for a
            # confidence-transported ledger. Keep this diagnostic paired by
            # update family instead of reporting an incomparable difference.
            if is_transport_policy(proposed_trajectory.policy) != is_transport_policy(
                random_trajectory.policy
            ):
                continue
            take = list(range(min(result.core_size, len(random_trajectory.ledger))))
            random_logit = extractor.posterior_for_indices(random_trajectory, take)
            random_deltas.append(abs(result.full_logit - random_logit))
    metrics["mean_random_core_substitution_delta"] = (
        float(np.mean(random_deltas)) if random_deltas else float("nan")
    )
    metrics["random_core_substitution_comparable_cases"] = len(random_deltas)
    metrics["core_more_necessary_than_noncore"] = (
        bool(metrics["mean_core_removal_delta"] > metrics["mean_noncore_removal_delta"])
        if nontrivial
        else False
    )
    return metrics, results
