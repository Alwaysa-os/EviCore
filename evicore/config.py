from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class PriorConfig:
    folds: int = 3
    max_iter: int = 120
    learning_rate: float = 0.06
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 40
    alert_rate: float = 0.01
    max_train_samples: int = 0


@dataclass
class EvidenceConfig:
    encoder: str = "set_attention"
    type_buckets: int = 8
    hidden_dim: int = 128
    attention_heads: int = 4
    dropout: float = 0.15
    epochs: int = 30
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    rank_weight: float = 0.15
    progress_weight: float = 0.2
    progress_margin: float = 0.01
    prefix_direction_weight: float = 0.0
    structural_pair_weight: float = 0.0
    structural_pair_margin: float = 0.01
    structural_pair_threshold: float = 0.002
    structural_pair_direction_weight: float = 0.5
    robust_set_weight: float = 0.0
    robust_set_temperature: float = 8.0
    robust_set_tail_fraction: float = 0.5
    robust_set_direction_weight: float = 0.5
    extremal_dominance_weight: float = 0.0
    extremal_dominance_margin: float = 0.02
    extremal_dominance_temperature: float = 8.0
    preserve_candidate_groups: bool = False
    structure_span_threshold: float = 0.01
    direction_quality_floor: float = 0.15
    structure_direction_weight: float = 0.0
    attribute_consistency_weight: float = 0.0
    attribute_mask_probability: float = 0.5
    candidate_augmentations: int = 0
    structure_relation_features: bool = False
    max_train_queries: int = 6000
    max_valid_queries: int = 1500
    negative_ratio: int = 8
    rollout_steps: int = 6
    max_candidates: int = 32
    patience: int = 6


@dataclass
class NavigatorConfig:
    max_train_queries: int = 4000
    states_per_query: int = 4
    actions_per_state: int = 8
    max_iter: int = 160
    learning_rate: float = 0.06
    max_leaf_nodes: int = 31
    min_samples_leaf: int = 30
    query_cost: float = 0.002
    rank_gain_weight: float = 0.2
    min_value: float = 0.0
    risk_fallback: bool = True
    risk_fallback_margin: float = 0.0
    max_steps: int = 6
    max_candidates: int = 32
    future_discount: float = 0.8
    core_credit_weight: float = 0.5
    redundancy_weight: float = 0.01
    value_ensemble_size: int = 5
    bootstrap_fraction: float = 0.8
    ucb_weight: float = 0.25
    transport_confidence_power: float = 0.5
    transport_threshold_floor: float = 0.75
    transport_response_gate: str = "none"
    transport_response_slope: float = 8.0
    transport_response_floor: float = 0.1
    # Direction-specific calibration of the confidence-polarity transport.
    # Defaults preserve the original symmetric update exactly.
    transport_up_scale: float = 1.0
    transport_down_scale: float = 1.0
    transport_scale_calibration: str = "fixed"
    transport_scale_grid: list[float] = field(
        default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    )
    transport_calibration_min_class_progress: float = 0.0
    consensus_action_objective: str = "directional"
    consensus_regret_weight: float = 0.5
    transport_confidence_floor: float = 0.0
    consensus_signature_mode: str = "raw"
    transport_update_mode: str = "polarity"
    transport_conflict_scale: float = 0.0
    consensus_action_calibration: str = "analytic"
    consensus_action_reliability_weight: float = 0.5
    consensus_action_feature_mode: str = "full"


@dataclass
class CoreConfig:
    confidence_margin: float = 0.25
    max_exact_actions: int = 12
    # Historical JSON files predate the explicit fallback option.
    paper_fallback: bool = False


@dataclass
class EvaluationConfig:
    query_node_limit: int = 5000
    recall_k_rate: float = 0.01
    min_ap_gain: float = 0.0005
    min_queried_positives: int = 20
    min_core_cases: int = 30
    min_navigator_rows: int = 1000
    query_scheduler: str = "audited_boundary"
    proposed_policy: str = "boundary_core_fixed"
    core_policy: str = "boundary_core"
    matched_budget_steps: int = 2
    policies: list[str] = field(
        default_factory=lambda: [
            "random",
            "risk_greedy",
            "decision_value",
            "decision_value_fixed",
            "boundary_core",
            "boundary_core_fixed",
        ]
    )
    seed: int = 42
    save_trajectories: bool = True
    save_scores: bool = True
    save_cores: bool = True
    valid_query_node_limit: int = 0
    save_valid_scores: bool = False
    save_valid_trajectories: bool = False
    save_valid_cores: bool = False
    external_query_scores: str = ""
    external_query_score_key: str = "stage3_probability"
    save_core_controls: bool = False
    core_control_repetitions: int = 20


@dataclass
class ExperimentConfig:
    prior: PriorConfig = field(default_factory=PriorConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    navigator: NavigatorConfig = field(default_factory=NavigatorConfig)
    core: CoreConfig = field(default_factory=CoreConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(
            prior=PriorConfig(**raw.get("prior", {})),
            evidence=EvidenceConfig(**raw.get("evidence", {})),
            navigator=NavigatorConfig(**raw.get("navigator", {})),
            core=CoreConfig(**raw.get("core", {})),
            evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
