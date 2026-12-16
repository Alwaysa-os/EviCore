from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, TensorDataset

from .config import EvidenceConfig
from .data import GraphData
from .representation import EvidenceFeatureBuilder, TraversalState


@dataclass
class QuerySample:
    node_ids: np.ndarray
    weights: np.ndarray


@dataclass
class PrefixDataset:
    context: np.ndarray
    state: np.ndarray
    prior_logit: np.ndarray
    label: np.ndarray
    weight: np.ndarray
    query_id: np.ndarray
    step: np.ndarray
    sequence: np.ndarray
    group_id: np.ndarray
    candidate_quality: np.ndarray

    def __len__(self) -> int:
        return int(len(self.label))


class GroupBatchSampler(Sampler[list[int]]):
    """Shuffle candidate sets as units so set losses see complete groups."""

    def __init__(self, group_id: np.ndarray, batch_size: int, generator: torch.Generator):
        self.batch_size = int(batch_size)
        self.generator = generator
        units: list[list[int]] = []
        grouped = group_id >= 0
        for group in np.unique(group_id[grouped]):
            units.append(np.flatnonzero(group_id == group).astype(int).tolist())
        units.extend([[int(index)] for index in np.flatnonzero(~grouped)])
        self.units = units

    def __iter__(self):
        order = torch.randperm(len(self.units), generator=self.generator).tolist()
        batch: list[int] = []
        for unit_index in order:
            unit = self.units[unit_index]
            if batch and len(batch) + len(unit) > self.batch_size:
                yield batch
                batch = []
            batch.extend(unit)
        if batch:
            yield batch

    def __len__(self) -> int:
        return max(1, int(np.ceil(sum(map(len, self.units)) / self.batch_size)))


def stratified_query_sample(
    data: GraphData,
    mask: np.ndarray,
    connected_mask: np.ndarray,
    max_queries: int,
    negative_ratio: int,
    rng: np.random.Generator,
) -> QuerySample:
    eligible = mask & connected_mask & data.labeled_mask
    positives = np.flatnonzero(eligible & (data.y == 1))
    negatives = np.flatnonzero(eligible & (data.y == 0))
    if len(positives) == 0 or len(negatives) == 0:
        raise ValueError("Connected query sample must contain both classes")

    max_pos = max(1, max_queries // (negative_ratio + 1))
    selected_pos = (
        positives if len(positives) <= max_pos else rng.choice(positives, max_pos, replace=False)
    )
    max_neg = min(
        len(negatives), max_queries - len(selected_pos), negative_ratio * len(selected_pos)
    )
    selected_neg = (
        negatives if len(negatives) <= max_neg else rng.choice(negatives, max_neg, replace=False)
    )
    nodes = np.concatenate([selected_pos, selected_neg]).astype(np.int64)
    rng.shuffle(nodes)
    weights = np.where(
        data.y[nodes] == 1,
        len(positives) / max(len(selected_pos), 1),
        len(negatives) / max(len(selected_neg), 1),
    ).astype(np.float32)
    weights /= max(float(weights.mean()), 1e-6)
    return QuerySample(nodes, weights)


def build_prefix_dataset(
    data: GraphData,
    builder: EvidenceFeatureBuilder,
    sample: QuerySample,
    prior_probability: np.ndarray,
    prior_logit: np.ndarray,
    rollout_steps: int,
    max_candidates: int,
    seed: int,
    candidate_augmentations: int = 0,
) -> PrefixDataset:
    contexts: list[np.ndarray] = []
    states: list[np.ndarray] = []
    priors: list[float] = []
    labels: list[int] = []
    weights: list[float] = []
    queries: list[int] = []
    steps: list[int] = []
    sequences: list[np.ndarray] = []
    groups: list[int] = []
    next_group = 0

    for offset, (query, query_weight) in enumerate(zip(sample.node_ids, sample.weights)):
        query = int(query)
        rng = np.random.default_rng(seed + 104729 * (offset + 1) + query)
        traversal = TraversalState.start(query)
        for step in range(1, rollout_steps + 1):
            candidates = builder.candidates(traversal, max_candidates, rng)
            if not candidates:
                break
            # Mixed behavior policy supplies coverage without becoming an evidence feature.
            if (offset + step) % 2 == 0:
                chosen = candidates[int(rng.integers(len(candidates)))]
            else:
                chosen = max(candidates, key=lambda a: float(prior_probability[a.neighbor]))
            if candidate_augmentations > 0:
                augmentation_count = min(int(candidate_augmentations), len(candidates))
                augmentation_indices = rng.choice(
                    len(candidates), augmentation_count, replace=False
                )
                # All counterfactual prefixes below share the same pre-action
                # state.  A group id makes this latent candidate set explicit
                # to response-level objectives without leaking action identity.
                group = next_group
                next_group += 1
                for candidate_index in augmentation_indices:
                    candidate = candidates[int(candidate_index)]
                    candidate_observation = builder.observe(query, candidate)
                    candidate_observations = traversal.observations + [candidate_observation]
                    contexts.append(data.x[query])
                    states.append(builder.summarize(candidate_observations))
                    priors.append(float(prior_logit[query]))
                    labels.append(int(data.y[query]))
                    weights.append(float(query_weight))
                    queries.append(query)
                    steps.append(step)
                    sequences.append(builder.pad_sequence(candidate_observations, rollout_steps))
                    groups.append(group)
            else:
                group = -1
            traversal.add(chosen, builder.observe(query, chosen))
            contexts.append(data.x[query])
            states.append(builder.summarize(traversal.observations))
            priors.append(float(prior_logit[query]))
            labels.append(int(data.y[query]))
            weights.append(float(query_weight))
            queries.append(query)
            steps.append(step)
            sequences.append(builder.pad_sequence(traversal.observations, rollout_steps))
            groups.append(group if candidate_augmentations > 0 else -1)

    if not labels:
        raise ValueError(
            "No graph prefixes could be generated; check that sampled nodes have usable edges"
        )
    sequence_array = np.asarray(sequences, dtype=np.float32)
    group_array = np.asarray(groups, dtype=np.int64)
    # Structural span is measured only within a counterfactual group.  The
    # last descriptor row is the newly acquired action; historical rows are
    # shared by all candidates and therefore do not contribute to the span.
    quality_array = np.ones(len(sequence_array), dtype=np.float32)
    for group in np.unique(group_array[group_array >= 0]):
        indices = np.flatnonzero(group_array == group)
        signatures = []
        for index in indices:
            rows = sequence_array[index, :, : builder.descriptor_dim]
            mask = np.abs(rows).sum(axis=1) > 1e-8
            signatures.append(
                rows[np.flatnonzero(mask)[-1]] if np.any(mask) else np.zeros(builder.descriptor_dim)
            )
        matrix = np.asarray(signatures, dtype=np.float32)
        center = matrix.mean(axis=0, keepdims=True)
        span = np.linalg.norm(matrix - center, axis=1)
        scale = float(span.max())
        if scale > 1e-8:
            quality_array[indices] = (span / scale).astype(np.float32)
        else:
            quality_array[indices] = 0.0
    return PrefixDataset(
        context=np.asarray(contexts, dtype=np.float32),
        state=np.asarray(states, dtype=np.float32),
        prior_logit=np.asarray(priors, dtype=np.float32),
        label=np.asarray(labels, dtype=np.float32),
        weight=np.asarray(weights, dtype=np.float32),
        query_id=np.asarray(queries, dtype=np.int64),
        step=np.asarray(steps, dtype=np.int16),
        sequence=sequence_array,
        group_id=group_array,
        candidate_quality=quality_array,
    )


class ResidualEvidenceNet(nn.Module):
    """History-conditioned residual with an exact zero-evidence invariant."""

    def __init__(self, context_dim: int, state_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.state_dim = state_dim
        input_dim = context_dim + state_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def evidence_delta(self, context: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        observed = self.encoder(torch.cat([context, state], dim=1)).squeeze(1)
        empty = self.encoder(torch.cat([context, torch.zeros_like(state)], dim=1)).squeeze(1)
        return observed - empty

    def forward(
        self, context: torch.Tensor, state: torch.Tensor, prior_logit: torch.Tensor
    ) -> torch.Tensor:
        return prior_logit + self.evidence_delta(context, state)


class SetAttentionEvidenceNet(nn.Module):
    """Relation-aware sequence encoder with attention-weighted evidence aggregation."""

    def __init__(
        self,
        context_dim: int,
        observation_dim: int,
        max_steps: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.max_steps = max_steps
        self.state_dim = 1 + 4 * observation_dim
        self.action_proj = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(max_steps, hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        self.sequence_encoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def score(self, context: torch.Tensor, sequence: torch.Tensor) -> torch.Tensor:
        mask = sequence.abs().sum(dim=2) > 1e-8
        action = self.action_proj(sequence) + self.position.unsqueeze(0)
        action, _ = self.sequence_encoder(action)
        context_h = self.context_proj(context)
        context_expanded = context_h.unsqueeze(1).expand_as(action)
        scores = self.attention(
            torch.cat([action, context_expanded, action - context_expanded], dim=2)
        ).squeeze(2)
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1) * mask.float()
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pooled = (weights.unsqueeze(2) * action).sum(dim=1) / denominator
        count = mask.float().sum(dim=1, keepdim=True) / max(float(self.max_steps), 1.0)
        return self.readout(torch.cat([context_h, pooled, count], dim=1)).squeeze(1)

    def evidence_delta(self, context: torch.Tensor, sequence: torch.Tensor) -> torch.Tensor:
        observed = self.score(context, sequence)
        empty = self.score(context, torch.zeros_like(sequence))
        return observed - empty

    def forward(
        self,
        context: torch.Tensor,
        state: torch.Tensor,
        prior_logit: torch.Tensor,
        sequence: torch.Tensor,
    ) -> torch.Tensor:
        del state
        return prior_logit + self.evidence_delta(context, sequence)


class EvidencePosteriorModel:
    def __init__(self, context_dim: int, state_dim: int, config: EvidenceConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        self.descriptor_dim = 10 + config.type_buckets
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        if config.encoder == "set_attention":
            self.net = SetAttentionEvidenceNet(
                context_dim,
                state_dim // 4,
                max_steps=config.rollout_steps,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            ).to(self.device)
            self.use_attention = True
        else:
            self.net = ResidualEvidenceNet(
                context_dim, state_dim, config.hidden_dim, config.dropout
            ).to(self.device)
            self.use_attention = False
        if not self.use_attention and (
            config.structural_pair_weight > 0.0
            or config.robust_set_weight > 0.0
            or config.structure_direction_weight > 0.0
            or config.attribute_consistency_weight > 0.0
        ):
            raise ValueError("Structure and attribute-intervention losses require set_attention")
        self.best_epoch = 0
        self.training_history: list[dict[str, float]] = []

    def _structural_pair_loss(
        self,
        full_posterior: torch.Tensor,
        structure_posterior: torch.Tensor,
        prior: torch.Tensor,
        label: torch.Tensor,
        group_id: torch.Tensor,
        candidate_quality: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Align full-view candidate ordering with the structure-only view.

        The structure branch supplies a detached, local ordering target.  Only
        pairs with a meaningful structural gap are used, preventing noise or
        collapsed structure responses from dictating the full evidence score.
        Signed responses make the same objective work for fraud and normal
        queries: larger means more label-consistent evidence in both classes.
        """
        valid = group_id >= 0
        if int(valid.sum()) < 2:
            return full_posterior.new_tensor(0.0)
        if candidate_quality is None:
            candidate_quality = torch.ones_like(full_posterior)
        signed = 2.0 * label - 1.0
        full_response = signed * (full_posterior - prior)
        structural_response = signed * (structure_posterior - prior)
        losses = []
        loss_labels = []
        unique_groups = torch.unique(group_id[valid])
        for group in unique_groups:
            indices = torch.nonzero(group_id == group, as_tuple=False).flatten()
            if len(indices) < 2:
                continue
            # Pair all candidates in a small set; cap cost for pathological data.
            if len(indices) > 16:
                indices = indices[:16]
            left = indices.repeat_interleave(len(indices))
            right = indices.repeat(len(indices))
            keep = left < right
            left, right = left[keep], right[keep]
            structural_gap = structural_response[left] - structural_response[right]
            span_gate = torch.maximum(candidate_quality[left], candidate_quality[right]) >= float(
                self.config.structure_span_threshold
            )
            informative = span_gate & (
                structural_gap.abs().detach() >= float(self.config.structural_pair_threshold)
            )
            if not torch.any(informative):
                continue
            target = structural_gap.detach().sign()[informative]
            full_gap = full_response[left] - full_response[right]
            pair_loss = F.relu(
                float(self.config.structural_pair_margin) - target * full_gap[informative]
            ).mean()
            # Pair ordering alone is translation-invariant: the structure view
            # can rank actions perfectly while putting every response on the
            # wrong class side.  This anchor fixes the absolute signed side
            # only for structurally informative candidates.
            informative_indices = torch.unique(torch.cat([left[informative], right[informative]]))
            anchor = self._class_balanced_mean(
                F.relu(
                    self.config.progress_margin
                    - signed[informative_indices]
                    * (structure_posterior[informative_indices] - prior[informative_indices])
                ),
                label[informative_indices],
            )
            full_anchor = self._class_balanced_mean(
                F.relu(
                    self.config.progress_margin
                    - signed[informative_indices]
                    * (full_posterior[informative_indices] - prior[informative_indices])
                ),
                label[informative_indices],
            )
            losses.append(
                pair_loss
                + self.config.structural_pair_direction_weight * 0.5 * (anchor + full_anchor)
            )
            loss_labels.append(label[indices[0]])
        if not losses:
            return full_posterior.new_tensor(0.0)
        return self._class_balanced_mean(torch.stack(losses), torch.stack(loss_labels))

    def _robust_set_loss(
        self,
        posterior: torch.Tensor,
        prior: torch.Tensor,
        label: torch.Tensor,
        group_id: torch.Tensor,
        candidate_quality: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Constrain the lower tail of each candidate response set.

        A soft-min, rather than a batch mean, prevents a few favorable actions
        from masking directionally wrong candidates.  The temperature controls
        how closely the objective approaches the worst candidate while keeping
        gradients smooth for small candidate sets.
        """
        signed = (2.0 * label - 1.0) * (posterior - prior)
        valid = group_id >= 0
        if not torch.any(valid):
            return self._class_balanced_mean(F.relu(self.config.progress_margin - signed), label)
        if candidate_quality is None:
            candidate_quality = torch.ones_like(signed)
        tau = max(float(self.config.robust_set_temperature), 1e-3)
        set_losses = []
        set_labels = []
        for group in torch.unique(group_id[valid]):
            indices = torch.nonzero(group_id == group, as_tuple=False).flatten()
            if len(indices) == 0:
                continue
            informative = candidate_quality[indices] >= float(self.config.structure_span_threshold)
            if int(informative.sum()) >= 2:
                selected = indices[informative]
                tail_fraction = float(self.config.robust_set_tail_fraction)
                tail_count = max(1, int(np.ceil(tail_fraction * len(selected))))
                order = torch.argsort(signed[selected].detach())
                selected = selected[order[:tail_count]]
                weights = candidate_quality[selected].clamp_min(1e-3)
                weights = weights / weights.sum()
                # A weighted soft-min ignores zero-span actions while still
                # making high-span candidates dominate the lower tail.
                soft_min = (
                    -torch.logsumexp(-tau * signed[selected] + torch.log(weights), dim=0) / tau
                )
            else:
                # No structural distinction exists in this state.  Treating a
                # single arbitrary action as the worst candidate would invent
                # evidence, so use the group's mean response instead.
                soft_min = signed[indices].mean()
            tail_loss = F.relu(self.config.progress_margin - soft_min)
            # The tail term preserves within-set robustness, while this group
            # anchor prevents an entire candidate set from translating to the
            # wrong class side (the failure observed on sparse DGraphFin).
            group_anchor = F.relu(self.config.progress_margin - signed[indices].mean())
            set_losses.append(tail_loss + self.config.robust_set_direction_weight * group_anchor)
            set_labels.append(label[indices[0]])
        if not set_losses:
            return signed.new_tensor(0.0)
        return self._class_balanced_mean(torch.stack(set_losses), torch.stack(set_labels))

    def _extremal_dominance_loss(
        self,
        posterior: torch.Tensor,
        prior: torch.Tensor,
        label: torch.Tensor,
        group_id: torch.Tensor,
    ) -> torch.Tensor:
        """Require a label-consistent extreme to dominate counterevidence.

        Unlike a soft-min objective, this does not require every candidate to
        move correctly. It only prevents the strongest wrong-side response
        from exceeding the strongest supporting response in the same state.
        """
        signed = (2.0 * label - 1.0) * (posterior - prior)
        valid = group_id >= 0
        if not torch.any(valid):
            return signed.new_tensor(0.0)
        tau = max(float(self.config.extremal_dominance_temperature), 1e-3)
        losses = []
        labels = []
        for group in torch.unique(group_id[valid]):
            indices = torch.nonzero(group_id == group, as_tuple=False).flatten()
            if len(indices) < 2:
                continue
            values = signed[indices]
            normalizer = np.log(float(len(indices))) / tau
            support = torch.logsumexp(tau * values, dim=0) / tau - normalizer
            counter = torch.logsumexp(-tau * values, dim=0) / tau - normalizer
            support_loss = F.relu(float(self.config.progress_margin) - support)
            dominance_loss = F.relu(
                float(self.config.extremal_dominance_margin) - (support - counter)
            )
            losses.append(support_loss + dominance_loss)
            labels.append(label[indices[0]])
        if not losses:
            return signed.new_tensor(0.0)
        return self._class_balanced_mean(torch.stack(losses), torch.stack(labels))

    @staticmethod
    def _class_balanced_mean(values: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        parts = []
        for positive in (False, True):
            take = label > 0.5 if positive else label <= 0.5
            if torch.any(take):
                parts.append(values[take].mean())
        if not parts:
            return values.new_tensor(0.0)
        return torch.stack(parts).mean()

    def _signed_margin_loss(
        self,
        posterior: torch.Tensor,
        prior: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        signed_delta = (2.0 * label - 1.0) * (posterior - prior)
        violation = F.relu(self.config.progress_margin - signed_delta)
        return self._class_balanced_mean(violation, label)

    def _quality_gated_direction_loss(
        self,
        posterior: torch.Tensor,
        prior: torch.Tensor,
        label: torch.Tensor,
        candidate_quality: torch.Tensor,
    ) -> torch.Tensor:
        """Apply direction margins in proportion to identifiable structure.

        A candidate whose structural signature is indistinguishable from the
        rest of its state cannot be assigned a reliable action-level direction.
        Such candidates fall back to BCE/progress supervision instead of
        injecting a contradictory gradient into sparse graphs.
        """
        signed_delta = (2.0 * label - 1.0) * (posterior - prior)
        violation = F.relu(self.config.progress_margin - signed_delta)
        # A small floor preserves attribute-only evidence when structural
        # descriptors tie, while the quality term still prioritizes candidates
        # whose action structure is identifiable.
        floor = float(self.config.direction_quality_floor)
        weights = floor + (1.0 - floor) * candidate_quality.clamp(0.0, 1.0)
        parts = []
        for positive in (False, True):
            take = (label <= 0.5) if not positive else (label > 0.5)
            if torch.any(take):
                parts.append(
                    (violation[take] * weights[take]).sum() / weights[take].sum().clamp_min(1e-6)
                )
        if not parts:
            return self._signed_margin_loss(posterior, prior, label)
        return torch.stack(parts).mean()

    def _structure_sequence(self, sequence: torch.Tensor) -> torch.Tensor:
        structure = sequence.clone()
        structure[:, :, self.descriptor_dim :] = 0.0
        return structure

    def _attribute_intervention_sequence(self, sequence: torch.Tensor) -> torch.Tensor:
        intervened = sequence.clone()
        attributes = intervened[:, :, self.descriptor_dim :]
        probability = float(self.config.attribute_mask_probability)
        if probability <= 0.0:
            return intervened
        if probability >= 1.0:
            attributes.zero_()
            return intervened
        keep = (torch.rand_like(attributes) >= probability).to(attributes.dtype)
        attributes.mul_(keep / (1.0 - probability))
        return intervened

    @staticmethod
    def _tensor_dataset(dataset: PrefixDataset) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(dataset.context),
            torch.from_numpy(dataset.state),
            torch.from_numpy(dataset.prior_logit),
            torch.from_numpy(dataset.label),
            torch.from_numpy(dataset.weight),
            torch.from_numpy(dataset.sequence),
            torch.from_numpy(dataset.group_id),
            torch.from_numpy(dataset.candidate_quality),
        )

    def fit(self, train: PrefixDataset, valid: PrefixDataset) -> list[dict[str, float]]:
        generator = torch.Generator().manual_seed(self.seed)
        tensor_dataset = self._tensor_dataset(train)
        if self.config.preserve_candidate_groups:
            loader = DataLoader(
                tensor_dataset,
                batch_sampler=GroupBatchSampler(train.group_id, self.config.batch_size, generator),
            )
        else:
            loader = DataLoader(
                tensor_dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                generator=generator,
            )
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        best_loss = float("inf")
        best_state = None
        stale = 0

        for epoch in range(1, self.config.epochs + 1):
            self.net.train()
            train_loss = 0.0
            train_weight = 0.0
            train_prefix_direction = 0.0
            train_structure_direction = 0.0
            train_attribute_consistency = 0.0
            train_structural_pair = 0.0
            train_robust_set = 0.0
            train_extremal_dominance = 0.0
            train_batches = 0
            for (
                context,
                state,
                prior,
                label,
                weight,
                sequence,
                group_id,
                candidate_quality,
            ) in loader:
                context = context.to(self.device)
                state = state.to(self.device)
                prior = prior.to(self.device)
                label = label.to(self.device)
                weight = weight.to(self.device)
                sequence = sequence.to(self.device)
                group_id = group_id.to(self.device)
                candidate_quality = candidate_quality.to(self.device)
                posterior = self.net(context, state, prior, sequence)
                point_loss = F.binary_cross_entropy_with_logits(posterior, label, reduction="none")
                proper_loss = (point_loss * weight).sum() / weight.sum().clamp_min(1e-6)

                positive = posterior[label > 0.5]
                negative = posterior[label <= 0.5]
                if len(positive) and len(negative):
                    pairs = min(len(positive), len(negative), 128)
                    rank_loss = F.softplus(-(positive[:pairs] - negative[:pairs])).mean()
                else:
                    rank_loss = posterior.new_tensor(0.0)
                delta = posterior - prior
                if len(positive) and len(negative):
                    positive_progress = delta[label > 0.5].mean()
                    negative_progress = -delta[label <= 0.5].mean()
                    progress_loss = F.relu(self.config.progress_margin - positive_progress)
                    progress_loss = progress_loss + F.relu(
                        self.config.progress_margin - negative_progress
                    )
                else:
                    progress_loss = posterior.new_tensor(0.0)
                prefix_direction_loss = self._quality_gated_direction_loss(
                    posterior, prior, label, candidate_quality
                )
                structural_pair_loss = posterior.new_tensor(0.0)
                if self.config.structural_pair_weight > 0.0:
                    structure_posterior = self.net(
                        context, state, prior, self._structure_sequence(sequence)
                    )
                    structural_pair_loss = self._structural_pair_loss(
                        posterior,
                        structure_posterior,
                        prior,
                        label,
                        group_id,
                        candidate_quality,
                    )
                robust_set_loss = posterior.new_tensor(0.0)
                if self.config.robust_set_weight > 0.0:
                    robust_set_loss = self._robust_set_loss(
                        posterior, prior, label, group_id, candidate_quality
                    )
                extremal_dominance_loss = posterior.new_tensor(0.0)
                if self.config.extremal_dominance_weight > 0.0:
                    extremal_dominance_loss = self._extremal_dominance_loss(
                        posterior, prior, label, group_id
                    )
                structure_direction_loss = posterior.new_tensor(0.0)
                if self.config.structure_direction_weight > 0.0:
                    structure_posterior = self.net(
                        context,
                        state,
                        prior,
                        self._structure_sequence(sequence),
                    )
                    structure_direction_loss = self._signed_margin_loss(
                        structure_posterior, prior, label
                    )
                attribute_consistency_loss = posterior.new_tensor(0.0)
                if self.config.attribute_consistency_weight > 0.0:
                    intervened_posterior = self.net(
                        context,
                        state,
                        prior,
                        self._attribute_intervention_sequence(sequence),
                    )
                    consistency = F.smooth_l1_loss(
                        intervened_posterior - prior,
                        (posterior - prior).detach(),
                        reduction="none",
                    )
                    attribute_consistency_loss = self._class_balanced_mean(
                        consistency, label
                    ) + self._signed_margin_loss(intervened_posterior, prior, label)
                loss = (
                    proper_loss
                    + self.config.rank_weight * rank_loss
                    + self.config.progress_weight * progress_loss
                    + self.config.prefix_direction_weight * prefix_direction_loss
                    + self.config.structural_pair_weight * structural_pair_loss
                    + self.config.robust_set_weight * robust_set_loss
                    + self.config.extremal_dominance_weight * extremal_dominance_loss
                    + self.config.structure_direction_weight * structure_direction_loss
                    + self.config.attribute_consistency_weight * attribute_consistency_loss
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                optimizer.step()
                train_loss += float(proper_loss.detach()) * float(weight.sum())
                train_weight += float(weight.sum())
                train_prefix_direction += float(prefix_direction_loss.detach())
                train_structure_direction += float(structure_direction_loss.detach())
                train_attribute_consistency += float(attribute_consistency_loss.detach())
                train_structural_pair += float(structural_pair_loss.detach())
                train_robust_set += float(robust_set_loss.detach())
                train_extremal_dominance += float(extremal_dominance_loss.detach())
                train_batches += 1

            valid_loss = self.weighted_log_loss(valid)
            valid_progress = self.progress_statistics(valid)
            valid_response = self.response_regularization_statistics(valid)
            valid_objective = (
                valid_loss
                + self.config.progress_weight * valid_progress["penalty"]
                + self.config.prefix_direction_weight * valid_response["prefix_direction_penalty"]
                + self.config.structural_pair_weight * valid_response["structural_pair_penalty"]
                + self.config.robust_set_weight * valid_response["robust_set_penalty"]
                + self.config.extremal_dominance_weight
                * valid_response["extremal_dominance_penalty"]
                + self.config.structure_direction_weight
                * valid_response["structure_direction_penalty"]
                + self.config.attribute_consistency_weight
                * valid_response["attribute_intervention_penalty"]
            )
            row = {
                "epoch": epoch,
                "train_log_loss": train_loss / max(train_weight, 1e-6),
                "valid_log_loss": valid_loss,
                "valid_objective": valid_objective,
                "valid_fraud_signed_progress": valid_progress["fraud_signed_progress"],
                "valid_normal_signed_progress": valid_progress["normal_signed_progress"],
                "train_prefix_direction_loss": train_prefix_direction / max(train_batches, 1),
                "train_structure_direction_loss": train_structure_direction / max(train_batches, 1),
                "train_attribute_consistency_loss": train_attribute_consistency
                / max(train_batches, 1),
                "train_structural_pair_loss": train_structural_pair / max(train_batches, 1),
                "train_robust_set_loss": train_robust_set / max(train_batches, 1),
                "train_extremal_dominance_loss": train_extremal_dominance / max(train_batches, 1),
                **valid_response,
            }
            self.training_history.append(row)
            if valid_objective < best_loss - 1e-5:
                best_loss = valid_objective
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.config.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self.training_history

    def response_regularization_statistics(self, dataset: PrefixDataset) -> dict[str, float]:
        full = self.predict_batch(
            dataset.context,
            dataset.state,
            dataset.prior_logit,
            dataset.sequence,
        )
        label = dataset.label.astype(np.float64)
        signed = 2.0 * label - 1.0

        def balanced(values: np.ndarray) -> float:
            parts = [
                float(values[label <= 0.5].mean()) if np.any(label <= 0.5) else float("nan"),
                float(values[label > 0.5].mean()) if np.any(label > 0.5) else float("nan"),
            ]
            finite = [value for value in parts if np.isfinite(value)]
            return float(np.mean(finite)) if finite else float("nan")

        quality = dataset.candidate_quality.astype(np.float64)
        quality_weights = float(self.config.direction_quality_floor) + (
            1.0 - float(self.config.direction_quality_floor)
        ) * np.clip(quality, 0.0, 1.0)

        def quality_balanced(values: np.ndarray) -> float:
            parts = []
            for positive in (False, True):
                take = (label > 0.5) if positive else (label <= 0.5)
                if np.any(take):
                    parts.append(float(np.average(values[take], weights=quality_weights[take])))
            return float(np.mean(parts)) if parts else balanced(values)

        full_violation = np.maximum(
            0.0,
            self.config.progress_margin - signed * (full - dataset.prior_logit),
        )
        result = {
            "prefix_direction_penalty": quality_balanced(full_violation),
            "prefix_correct_direction_rate": quality_balanced(
                (signed * (full - dataset.prior_logit) > 0.0).astype(np.float64)
            ),
            "structural_pair_penalty": 0.0,
            "structural_pair_order_rate": float("nan"),
            "robust_set_penalty": 0.0,
            "robust_set_direction_rate": float("nan"),
            "extremal_dominance_penalty": 0.0,
            "extremal_dominance_rate": float("nan"),
        }
        if (
            self.config.structural_pair_weight > 0.0
            or self.config.robust_set_weight > 0.0
            or self.config.extremal_dominance_weight > 0.0
        ):
            full_t = torch.as_tensor(full, dtype=torch.float32, device=self.device)
            prior_t = torch.as_tensor(dataset.prior_logit, dtype=torch.float32, device=self.device)
            label_t = torch.as_tensor(dataset.label, dtype=torch.float32, device=self.device)
            group_t = torch.as_tensor(dataset.group_id, dtype=torch.long, device=self.device)
            quality_t = torch.as_tensor(
                dataset.candidate_quality, dtype=torch.float32, device=self.device
            )
            structure_sequence = dataset.sequence.copy()
            structure_sequence[:, :, self.descriptor_dim :] = 0.0
            structure = self.predict_batch(
                dataset.context, dataset.state, dataset.prior_logit, structure_sequence
            )
            structure_t = torch.as_tensor(structure, dtype=torch.float32, device=self.device)
            if self.config.structural_pair_weight > 0.0:
                result["structural_pair_penalty"] = float(
                    self._structural_pair_loss(
                        full_t, structure_t, prior_t, label_t, group_t, quality_t
                    )
                    .detach()
                    .cpu()
                )
                # Fraction of informative within-state pairs whose ordering agrees.
                signed_t = 2.0 * label_t - 1.0
                full_r = signed_t * (full_t - prior_t)
                struct_r = signed_t * (structure_t - prior_t)
                agreements = []
                for group in torch.unique(group_t[group_t >= 0]):
                    idx = torch.nonzero(group_t == group, as_tuple=False).flatten()
                    if len(idx) < 2:
                        continue
                    left = idx.repeat_interleave(len(idx))
                    right = idx.repeat(len(idx))
                    keep = left < right
                    sg = (struct_r[left] - struct_r[right])[keep]
                    fg = (full_r[left] - full_r[right])[keep]
                    pair_quality = torch.maximum(quality_t[left], quality_t[right])[keep]
                    informative = (pair_quality >= float(self.config.structure_span_threshold)) & (
                        sg.abs() >= float(self.config.structural_pair_threshold)
                    )
                    if torch.any(informative):
                        agreements.append((sg[informative] * fg[informative] > 0).float())
                if agreements:
                    result["structural_pair_order_rate"] = float(torch.cat(agreements).mean().cpu())
            if self.config.robust_set_weight > 0.0:
                result["robust_set_penalty"] = float(
                    self._robust_set_loss(full_t, prior_t, label_t, group_t, quality_t)
                    .detach()
                    .cpu()
                )
                signed_response = (2.0 * dataset.label - 1.0) * (full - dataset.prior_logit)
                set_rates = []
                for group in np.unique(dataset.group_id[dataset.group_id >= 0]):
                    group_mask = dataset.group_id == group
                    values = signed_response[group_mask]
                    group_quality = dataset.candidate_quality[group_mask]
                    selected = group_quality >= float(self.config.structure_span_threshold)
                    if np.sum(selected) >= 2:
                        target = values[selected]
                        tail_count = max(
                            1,
                            int(np.ceil(float(self.config.robust_set_tail_fraction) * len(target))),
                        )
                        target = np.sort(target)[:tail_count]
                    else:
                        target = values
                    if len(target):
                        set_rates.append(
                            float(
                                np.min(target) > 0.0
                                if np.sum(selected) >= 2
                                else np.mean(target) > 0.0
                            )
                        )
                if set_rates:
                    result["robust_set_direction_rate"] = float(np.mean(set_rates))
            if self.config.extremal_dominance_weight > 0.0:
                result["extremal_dominance_penalty"] = float(
                    self._extremal_dominance_loss(full_t, prior_t, label_t, group_t).detach().cpu()
                )
                dominance = []
                signed_response = (2.0 * dataset.label - 1.0) * (full - dataset.prior_logit)
                for group in np.unique(dataset.group_id[dataset.group_id >= 0]):
                    values = signed_response[dataset.group_id == group]
                    if len(values) >= 2:
                        dominance.append(float(np.max(values) > np.max(-values)))
                if dominance:
                    result["extremal_dominance_rate"] = float(np.mean(dominance))
        if not self.use_attention:
            result.update(
                {
                    "structure_direction_penalty": 0.0,
                    "structure_correct_direction_rate": float("nan"),
                    "attribute_intervention_penalty": 0.0,
                }
            )
            return result

        structure_sequence = dataset.sequence.copy()
        structure_sequence[:, :, self.descriptor_dim :] = 0.0
        structure = self.predict_batch(
            dataset.context,
            dataset.state,
            dataset.prior_logit,
            structure_sequence,
        )
        structure_violation = np.maximum(
            0.0,
            self.config.progress_margin - signed * (structure - dataset.prior_logit),
        )
        intervened_sequence = dataset.sequence.copy()
        intervened_sequence[:, :, self.descriptor_dim :: 2] = 0.0
        intervened = self.predict_batch(
            dataset.context,
            dataset.state,
            dataset.prior_logit,
            intervened_sequence,
        )
        intervention_violation = np.maximum(
            0.0,
            self.config.progress_margin - signed * (intervened - dataset.prior_logit),
        )
        intervention_difference = np.abs(
            (intervened - dataset.prior_logit) - (full - dataset.prior_logit)
        )
        result.update(
            {
                "structure_direction_penalty": balanced(structure_violation),
                "structure_correct_direction_rate": balanced(
                    (signed * (structure - dataset.prior_logit) > 0.0).astype(np.float64)
                ),
                "attribute_intervention_penalty": balanced(
                    intervention_violation + intervention_difference
                ),
                "attribute_intervention_correct_direction_rate": balanced(
                    (signed * (intervened - dataset.prior_logit) > 0.0).astype(np.float64)
                ),
                "attribute_intervention_delta_difference": balanced(intervention_difference),
            }
        )
        return result

    def weighted_log_loss(self, dataset: PrefixDataset) -> float:
        logits = self.predict_batch(
            dataset.context, dataset.state, dataset.prior_logit, dataset.sequence
        )
        labels = dataset.label.astype(np.float64)
        losses = np.maximum(logits, 0.0) - logits * labels + np.log1p(np.exp(-np.abs(logits)))
        return float(np.average(losses, weights=dataset.weight))

    def progress_statistics(self, dataset: PrefixDataset) -> dict[str, float]:
        logits = self.predict_batch(
            dataset.context, dataset.state, dataset.prior_logit, dataset.sequence
        )
        delta = logits - dataset.prior_logit
        positive = dataset.label > 0.5
        negative = ~positive
        fraud = float(delta[positive].mean()) if positive.any() else float("nan")
        normal = float((-delta[negative]).mean()) if negative.any() else float("nan")
        penalty = 0.0
        if np.isfinite(fraud):
            penalty += max(0.0, self.config.progress_margin - fraud)
        if np.isfinite(normal):
            penalty += max(0.0, self.config.progress_margin - normal)
        return {
            "fraud_signed_progress": fraud,
            "normal_signed_progress": normal,
            "penalty": float(penalty),
        }

    def predict_batch(
        self,
        context: np.ndarray,
        state: np.ndarray,
        prior_logit: np.ndarray,
        sequence: np.ndarray | None = None,
    ) -> np.ndarray:
        self.net.eval()
        outputs = []
        batch = max(self.config.batch_size * 2, 256)
        with torch.no_grad():
            for start in range(0, len(context), batch):
                stop = start + batch
                c = torch.as_tensor(context[start:stop], dtype=torch.float32, device=self.device)
                s = torch.as_tensor(state[start:stop], dtype=torch.float32, device=self.device)
                p = torch.as_tensor(
                    prior_logit[start:stop], dtype=torch.float32, device=self.device
                )
                if self.use_attention:
                    if sequence is None:
                        sequence = np.zeros(
                            (
                                len(context),
                                self.config.rollout_steps,
                                self.net.action_proj[0].in_features,
                            ),
                            dtype=np.float32,
                        )
                    seq = torch.as_tensor(
                        sequence[start:stop], dtype=torch.float32, device=self.device
                    )
                    outputs.append(self.net(c, s, p, seq).cpu().numpy())
                else:
                    outputs.append(self.net(c, s, p).cpu().numpy())
        return np.concatenate(outputs).astype(np.float32)

    def posterior(
        self,
        context: np.ndarray,
        state: np.ndarray,
        prior_logit: float,
        sequence: np.ndarray | None = None,
    ) -> float:
        result = self.predict_batch(
            context.reshape(1, -1).astype(np.float32),
            state.reshape(1, -1).astype(np.float32),
            np.asarray([prior_logit], dtype=np.float32),
            sequence.reshape(1, *sequence.shape).astype(np.float32)
            if sequence is not None
            else None,
        )
        return float(result[0])

    def save(self, path: str) -> None:
        if self.use_attention:
            context_dim = self.net.context_proj[0].in_features
        else:
            context_dim = self.net.encoder[0].in_features - self.net.state_dim
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "context_dim": context_dim,
                "state_dim": self.net.state_dim,
                "encoder": "set_attention" if self.use_attention else "flat",
                "config": self.config.__dict__,
                "best_epoch": self.best_epoch,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, seed: int = 42) -> "EvidencePosteriorModel":
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        config = EvidenceConfig(**payload["config"])
        model = cls(
            int(payload["context_dim"]),
            int(payload["state_dim"]),
            config,
            seed,
        )
        model.net.load_state_dict(payload["state_dict"])
        model.net.to(model.device)
        model.net.eval()
        model.best_epoch = int(payload.get("best_epoch", 0))
        return model
