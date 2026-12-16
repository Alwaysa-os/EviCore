from __future__ import annotations

import json
import random
import time
from copy import copy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from .config import ExperimentConfig
from .core import MinimalSufficientCoreExtractor, evaluate_cores
from .data import GraphData, GraphIndex
from .evidence import (
    EvidencePosteriorModel,
    QuerySample,
    build_prefix_dataset,
    stratified_query_sample,
)
from .metrics import evaluate_binary, logit, sigmoid
from .navigator import (
    BoundaryCoreValueModel,
    CounterfactualConsensusSelector,
    DecisionValueModel,
    EvidenceTrajectory,
    PolicyRunner,
    is_consensus_policy,
    trajectories_summary,
)
from .prior import CrossFittedPrior, PriorResult, audit_error_lift
from .representation import EvidenceFeatureBuilder


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


class ExperimentRunner:
    def __init__(
        self,
        data_path: str,
        output_dir: str,
        config: ExperimentConfig,
        stage2_path: str | None = None,
        resume_dir: str | None = None,
        prior_dir: str | None = None,
    ):
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.stage2_path = stage2_path
        self.resume_dir = Path(resume_dir) if resume_dir else None
        self.prior_dir = Path(prior_dir) if prior_dir else None
        self.seed = config.evaluation.seed
        self.external_query_scores: np.ndarray | None = None
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.results: dict[str, Any] = {
            "protocol": {
                "train": "model fitting only",
                "valid": "early stopping, direction selection and transfer fitting",
                "test": "final module comparison only",
                "seed": self.seed,
            },
            "config": config.to_dict(),
        }

    def run(self, stage: str = "all") -> dict[str, Any]:
        started = time.time()
        data = GraphData.load(self.data_path, self.stage2_path)
        if self.config.evaluation.external_query_scores:
            self.external_query_scores = self._load_external_query_scores(
                self.config.evaluation.external_query_scores,
                self.config.evaluation.external_query_score_key,
                data.num_nodes,
            )
        graph = GraphIndex(data)
        connected_mask = graph.total_degree > 0
        self.results["data"] = {
            "source": data.source_path,
            "num_nodes": data.num_nodes,
            "num_edges": data.num_edges,
            "feature_dim": data.x.shape[1],
            "train_nodes": int(data.train_mask.sum()),
            "valid_nodes": int(data.valid_mask.sum()),
            "test_nodes": int(data.test_mask.sum()),
            "connected_train_nodes": int((data.train_mask & connected_mask).sum()),
            "connected_valid_nodes": int((data.valid_mask & connected_mask).sum()),
            "connected_test_nodes": int((data.test_mask & connected_mask).sum()),
        }

        if self.resume_dir is None and self.prior_dir is None:
            prior_model = CrossFittedPrior(self.config.prior, self.seed)
            prior = prior_model.fit_predict(data.x, data.y, data.train_mask)
            joblib.dump(prior_model, self.output_dir / "prior.joblib", compress=3)
            self.results["prior_training"] = {
                "full_train_nodes": prior_model.full_train_count,
                "fit_train_nodes": prior_model.fit_train_count,
                "subsampled": prior_model.fit_train_count < prior_model.full_train_count,
            }
            np.savez_compressed(
                self.output_dir / "prior_outputs.npz",
                raw_probability=prior.raw_probability,
                calibrated_probability=prior.probability,
                posterior_logit=prior.posterior_logit,
                uncertainty=prior.uncertainty,
                reliability=prior.reliability,
                predicted_error=prior.predicted_error,
                query_priority=prior.query_priority,
                boundary_logit=np.asarray([prior.boundary_logit], dtype=np.float32),
            )
        elif self.resume_dir is not None:
            prior = self._load_prior(self.resume_dir / "prior_outputs.npz")
            self.results["protocol"]["resumed_prior_and_evidence_from"] = str(
                self.resume_dir.resolve()
            )
        else:
            prior = self._load_prior(self.prior_dir / "prior_outputs.npz")
            self.results["protocol"]["resumed_prior_from"] = str(self.prior_dir.resolve())
        self._record_prior(data, prior)
        if stage == "prior":
            return self._finish(started)

        rng = np.random.default_rng(self.seed)
        if self.resume_dir is None:
            evidence_config = self.config.evidence
        else:
            evidence = EvidencePosteriorModel.load(
                str(self.resume_dir / "evidence_model.pt"), self.seed
            )
            evidence_config = evidence.config
        builder = EvidenceFeatureBuilder(
            data,
            graph,
            evidence_config.type_buckets,
            evidence_config.structure_relation_features,
        )
        train_sample = stratified_query_sample(
            data,
            data.train_mask,
            connected_mask,
            evidence_config.max_train_queries,
            evidence_config.negative_ratio,
            rng,
        )
        if self.resume_dir is None:
            valid_sample, validation_source = self._validation_sample(
                data, connected_mask, rng, train_sample
            )
            train_prefix = build_prefix_dataset(
                data,
                builder,
                train_sample,
                prior.probability,
                prior.posterior_logit,
                evidence_config.rollout_steps,
                evidence_config.max_candidates,
                self.seed,
                evidence_config.candidate_augmentations,
            )
            valid_prefix = build_prefix_dataset(
                data,
                builder,
                valid_sample,
                prior.probability,
                prior.posterior_logit,
                evidence_config.rollout_steps,
                evidence_config.max_candidates,
                self.seed + 1,
                evidence_config.candidate_augmentations,
            )
            evidence = EvidencePosteriorModel(
                data.x.shape[1], builder.state_dim, evidence_config, self.seed
            )
            history = evidence.fit(train_prefix, valid_prefix)
            evidence.save(str(self.output_dir / "evidence_model.pt"))
            self.results["evidence_model"] = {
                "train_prefixes": len(train_prefix),
                "valid_prefixes": len(valid_prefix),
                "validation_source": validation_source,
                "best_epoch": evidence.best_epoch,
                "best_valid_log_loss": min(row["valid_log_loss"] for row in history),
                "best_valid_objective": min(row["valid_objective"] for row in history),
                "best_epoch_validation": history[evidence.best_epoch - 1],
                "empty_state_delta_max_abs": self._empty_state_invariant(
                    data, builder, evidence, prior
                ),
                "uses_s1_s2_as_graph_evidence": False,
            }
        else:
            if builder.state_dim != evidence.net.state_dim:
                raise ValueError(
                    "Checkpoint evidence dimensions do not match the configured feature builder"
                )
            self.results["evidence_model"] = {
                "loaded_from": str((self.resume_dir / "evidence_model.pt").resolve()),
                "best_epoch": evidence.best_epoch,
                "empty_state_delta_max_abs": self._empty_state_invariant(
                    data, builder, evidence, prior
                ),
                "uses_s1_s2_as_graph_evidence": False,
            }

        scheduled_queries = self._scheduled_test_queries(data, graph, prior)
        base_runner = PolicyRunner(
            data,
            builder,
            evidence,
            prior.probability,
            prior.posterior_logit,
            prior.boundary_logit,
            self.config.navigator,
            value_model=None,
            seed=self.seed,
        )
        random_metrics, random_trajectories, random_scores = self._evaluate_policy(
            data, base_runner, "random", scheduled_queries
        )
        self.results["evidence_random_navigation"] = random_metrics
        self.results["evidence_random_navigation"]["delta_ap_vs_prior"] = (
            random_metrics["prediction"]["ap"] - self.results["prior"]["calibrated"]["ap"]
        )
        if stage == "evidence":
            self._save_trajectories("random", random_trajectories)
            self._save_scores(data, {"prior": prior.probability, "random": random_scores})
            return self._finish(started)

        nav_sample = self._subsample_query_sample(
            train_sample, self.config.navigator.max_train_queries, rng
        )
        needs_legacy_value = any(
            policy.startswith("decision_value") for policy in self.config.evaluation.policies
        )
        value_model: DecisionValueModel | None = None
        if needs_legacy_value:
            value_model = DecisionValueModel(self.config.navigator, self.seed)
            nav_training = value_model.fit(
                data,
                builder,
                evidence,
                nav_sample,
                prior.probability,
                prior.posterior_logit,
                prior.boundary_logit,
            )
            self.results["navigator_training"] = nav_training
        needs_boundary_value = any(
            policy.startswith("boundary_core") for policy in self.config.evaluation.policies
        )
        boundary_value_model: BoundaryCoreValueModel | None = None
        if needs_boundary_value:
            boundary_value_model = BoundaryCoreValueModel(self.config.navigator, self.seed)
            boundary_training = boundary_value_model.fit(
                data,
                builder,
                evidence,
                nav_sample,
                prior.probability,
                prior.posterior_logit,
                prior.boundary_logit,
            )
            self.results["boundary_core_training"] = boundary_training
        needs_consensus_selector = any(
            is_consensus_policy(policy) for policy in self.config.evaluation.policies
        )
        consensus_selector: CounterfactualConsensusSelector | None = None
        if needs_consensus_selector:
            consensus_validation_sample = self._boundary_query_sample(
                data,
                data.valid_mask,
                connected_mask,
                prior,
                self.config.evidence.max_valid_queries,
                nav_sample,
            )
            consensus_selector = CounterfactualConsensusSelector(self.config.navigator, self.seed)
            consensus_training = consensus_selector.fit(
                data,
                builder,
                evidence,
                nav_sample,
                prior.probability,
                prior.posterior_logit,
                prior.boundary_logit,
                validation_sample=consensus_validation_sample,
            )
            consensus_training["global_train_fraud_queries"] = int(
                np.sum(data.y[nav_sample.node_ids] == 1)
            )
            consensus_training["global_train_normal_queries"] = int(
                np.sum(data.y[nav_sample.node_ids] == 0)
            )
            consensus_training["boundary_valid_fraud_queries"] = int(
                np.sum(data.y[consensus_validation_sample.node_ids] == 1)
            )
            consensus_training["boundary_valid_normal_queries"] = int(
                np.sum(data.y[consensus_validation_sample.node_ids] == 0)
            )
            self.results["consensus_selector_training"] = consensus_training
            if self.config.navigator.transport_scale_calibration != "fixed":
                calibration_queries = self._scheduled_queries(
                    data,
                    graph,
                    prior,
                    data.valid_mask,
                    self.config.evidence.max_valid_queries,
                )
                calibration = self._calibrate_transport_scales(
                    data,
                    builder,
                    evidence,
                    prior,
                    consensus_selector,
                    calibration_queries,
                )
                self.results["transport_scale_calibration"] = calibration
                self.results["config"]["navigator"]["transport_up_scale"] = (
                    self.config.navigator.transport_up_scale
                )
                self.results["config"]["navigator"]["transport_down_scale"] = (
                    self.config.navigator.transport_down_scale
                )
            # Keep fitted selector parameters without serializing graph or per-node inputs.
            saved_selector = copy(consensus_selector)
            saved_selector.builder = None
            saved_selector.prior_probability = np.empty(0, dtype=np.float64)
            joblib.dump(saved_selector, self.output_dir / "selector.joblib", compress=3)
        policy_runner = PolicyRunner(
            data,
            builder,
            evidence,
            prior.probability,
            prior.posterior_logit,
            prior.boundary_logit,
            self.config.navigator,
            value_model=value_model,
            boundary_value_model=boundary_value_model,
            consensus_selector=consensus_selector,
            seed=self.seed,
        )
        policy_results: dict[str, Any] = {}
        policy_trajectories: dict[str, list[EvidenceTrajectory]] = {"random": random_trajectories}
        score_columns: dict[str, np.ndarray] = {"prior": prior.probability, "random": random_scores}
        for policy in self.config.evaluation.policies:
            if policy == "random":
                policy_results[policy] = random_metrics
                continue
            metrics, trajectories, scores = self._evaluate_policy(
                data, policy_runner, policy, scheduled_queries
            )
            policy_results[policy] = metrics
            policy_trajectories[policy] = trajectories
            score_columns[policy] = scores

        valid_export: dict[str, Any] | None = None
        if self.config.evaluation.save_valid_scores:
            valid_limit = int(self.config.evaluation.valid_query_node_limit)
            if valid_limit <= 0:
                valid_limit = int(self.config.evaluation.query_node_limit)
            valid_queries = self._scheduled_queries(
                data, graph, prior, data.valid_mask, valid_limit
            )
            valid_policy = self.config.evaluation.proposed_policy
            valid_trajectories = [
                policy_runner.run(int(query), valid_policy) for query in valid_queries
            ]
            valid_scores = prior.probability.astype(np.float32).copy()
            for trajectory in valid_trajectories:
                valid_scores[trajectory.query] = float(sigmoid(trajectory.final_logit))
            self._save_scores_for_mask(
                data,
                data.valid_mask,
                {"prior": prior.probability, valid_policy: valid_scores},
                "valid_scores.csv",
            )
            valid_export = {
                "policy": valid_policy,
                "scheduled_queries": int(len(valid_queries)),
                "scheduled_positives": int(np.sum(data.y[valid_queries] == 1)),
                "prediction": evaluate_binary(
                    data.y[data.valid_mask],
                    valid_scores[data.valid_mask],
                    self.config.evaluation.recall_k_rate,
                ),
            }
            self.results["validation_navigation_export"] = valid_export
            if self.config.evaluation.save_valid_trajectories:
                self._save_trajectories(f"valid_{valid_policy}", valid_trajectories)
            if self.config.evaluation.save_valid_cores:
                valid_extractor = MinimalSufficientCoreExtractor(
                    data,
                    builder,
                    evidence,
                    prior.posterior_logit,
                    self.config.core,
                )
                valid_core_metrics, valid_core_results = evaluate_cores(
                    valid_extractor, valid_trajectories, {}
                )
                valid_export["dynamic_core"] = valid_core_metrics
                with (self.output_dir / "valid_minimal_cores.jsonl").open(
                    "w", encoding="utf-8"
                ) as handle:
                    for result in valid_core_results:
                        handle.write(
                            json.dumps(_json_safe(result.to_dict()), ensure_ascii=False) + "\n"
                        )
        self._add_matched_budget_metrics(
            data, policy_results, policy_trajectories, prior.probability
        )
        self.results["navigation_policies"] = policy_results
        proposed_policy = self.config.evaluation.proposed_policy
        if proposed_policy in policy_results:
            proposed_ap = policy_results[proposed_policy]["prediction"]["ap"]
            self.results["navigation_effect"] = {
                "proposed_policy": proposed_policy,
                "delta_ap_vs_random": proposed_ap - policy_results["random"]["prediction"]["ap"],
                "delta_ap_vs_risk_greedy": (
                    proposed_ap - policy_results["risk_greedy"]["prediction"]["ap"]
                    if "risk_greedy" in policy_results
                    else None
                ),
                "signed_progress_vs_random": (
                    policy_results[proposed_policy]["trajectory"]["mean_signed_evidence_progress"]
                    - policy_results["random"]["trajectory"]["mean_signed_evidence_progress"]
                ),
            }
            proposed_matched = policy_results[proposed_policy].get("matched_budget", {})
            random_matched = policy_results["random"].get("matched_budget", {})
            risk_matched = policy_results.get("risk_greedy", {}).get("matched_budget", {})
            self.results["navigation_effect"]["matched_budget_steps"] = (
                self.config.evaluation.matched_budget_steps
            )
            self.results["navigation_effect"]["delta_ap_vs_random_matched"] = proposed_matched.get(
                "prediction", {}
            ).get("ap", float("nan")) - random_matched.get("prediction", {}).get("ap", float("nan"))
            self.results["navigation_effect"]["delta_ap_vs_risk_greedy_matched"] = (
                proposed_matched.get("prediction", {}).get("ap", float("nan"))
                - risk_matched.get("prediction", {}).get("ap", float("nan"))
            )
        if "decision_value" in policy_results:
            self.results["legacy_navigation_effect"] = self._navigation_effect(
                policy_results, "decision_value"
            )
        if "boundary_core" in policy_results:
            self.results["adaptive_navigation_effect"] = self._navigation_effect(
                policy_results, "boundary_core"
            )
        if "consensus_action" in policy_results:
            self.results["consensus_navigation_effect"] = self._navigation_effect(
                policy_results, "consensus_action"
            )
        if "consensus_transport" in policy_results:
            self.results["transport_navigation_effect"] = self._navigation_effect(
                policy_results, "consensus_transport"
            )
        if self.config.evaluation.save_scores:
            self._save_scores(data, score_columns)
        if self.config.evaluation.save_trajectories:
            for policy, trajectories in policy_trajectories.items():
                self._save_trajectories(policy, trajectories)
        if stage == "navigation":
            return self._finish(started)

        core_policy = self.config.evaluation.core_policy
        if core_policy not in policy_trajectories:
            core_policy = "decision_value"
        proposed = policy_trajectories.get(core_policy, [])
        self.results["dynamic_core_policy"] = core_policy
        extractor = MinimalSufficientCoreExtractor(
            data,
            builder,
            evidence,
            prior.posterior_logit,
            self.config.core,
        )
        core_metrics, core_results = evaluate_cores(
            extractor,
            proposed,
            {trajectory.query: trajectory for trajectory in random_trajectories},
        )
        self.results["dynamic_core"] = core_metrics
        if self.config.evaluation.save_cores:
            with (self.output_dir / "minimal_cores.jsonl").open("w", encoding="utf-8") as handle:
                for result in core_results:
                    handle.write(
                        json.dumps(_json_safe(result.to_dict()), ensure_ascii=False) + "\n"
                    )

        self.results["go_no_go"] = self._go_no_go()
        return self._finish(started)

    @staticmethod
    def _load_prior(path: Path) -> PriorResult:
        with np.load(path) as archive:
            probability = archive["calibrated_probability"].astype(np.float32)
            posterior_logit = archive["posterior_logit"].astype(np.float32)
            boundary_logit = float(archive["boundary_logit"][0])
            predicted_error = archive["predicted_error"].astype(np.float32)
            uncertainty = archive["uncertainty"].astype(np.float32)
            if "query_priority" in archive.files:
                query_priority = archive["query_priority"].astype(np.float32)
            else:
                query_priority = (
                    (predicted_error + uncertainty)
                    / (0.25 + np.abs(posterior_logit - boundary_logit))
                ).astype(np.float32)
            return PriorResult(
                raw_probability=archive["raw_probability"].astype(np.float32),
                probability=probability,
                posterior_logit=posterior_logit,
                fold_std=np.zeros_like(probability),
                uncertainty=uncertainty,
                predicted_error=predicted_error,
                reliability=archive["reliability"].astype(np.float32),
                query_priority=query_priority,
                boundary_logit=boundary_logit,
                oof_train_probability=np.empty(0, dtype=np.float32),
            )

    @staticmethod
    def _navigation_effect(policies: dict[str, Any], proposed_policy: str) -> dict[str, Any]:
        proposed = policies[proposed_policy]
        proposed_ap = proposed["prediction"]["ap"]
        result = {
            "proposed_policy": proposed_policy,
            "delta_ap_vs_random": proposed_ap - policies["random"]["prediction"]["ap"],
            "signed_progress_vs_random": (
                proposed["trajectory"]["mean_signed_evidence_progress"]
                - policies["random"]["trajectory"]["mean_signed_evidence_progress"]
            ),
        }
        result["delta_ap_vs_risk_greedy"] = (
            proposed_ap - policies["risk_greedy"]["prediction"]["ap"]
            if "risk_greedy" in policies
            else None
        )
        return result

    def _record_prior(self, data: GraphData, prior: PriorResult) -> None:
        test = data.test_mask
        self.results["prior"] = {
            "raw_cross_fitted": evaluate_binary(
                data.y[test], prior.raw_probability[test], self.config.evaluation.recall_k_rate
            ),
            "calibrated": evaluate_binary(
                data.y[test], prior.probability[test], self.config.evaluation.recall_k_rate
            ),
            "audit": audit_error_lift(
                data.y, prior.probability, prior.predicted_error, data.test_mask
            ),
            "boundary_logit": prior.boundary_logit,
        }
        if data.legacy_s1 is not None:
            self.results["prior"]["legacy_s1"] = evaluate_binary(
                data.y[test], data.legacy_s1[test], self.config.evaluation.recall_k_rate
            )
        if data.legacy_s2 is not None:
            self.results["prior"]["legacy_s2"] = evaluate_binary(
                data.y[test], data.legacy_s2[test], self.config.evaluation.recall_k_rate
            )

    def _validation_sample(
        self,
        data: GraphData,
        connected_mask: np.ndarray,
        rng: np.random.Generator,
        train_sample: QuerySample,
    ) -> tuple[QuerySample, str]:
        try:
            return (
                stratified_query_sample(
                    data,
                    data.valid_mask,
                    connected_mask,
                    self.config.evidence.max_valid_queries,
                    self.config.evidence.negative_ratio,
                    rng,
                ),
                "valid_mask",
            )
        except ValueError:
            # This is intended only for aggressively edge-subsampled smoke fixtures.
            take = min(len(train_sample.node_ids), self.config.evidence.max_valid_queries)
            return (
                QuerySample(train_sample.node_ids[:take], train_sample.weights[:take]),
                "train_fallback_for_sparse_smoke_only",
            )

    @staticmethod
    def _subsample_query_sample(
        sample: QuerySample, limit: int, rng: np.random.Generator
    ) -> QuerySample:
        if limit <= 0 or len(sample.node_ids) <= limit:
            return sample
        keep = rng.choice(len(sample.node_ids), limit, replace=False)
        return QuerySample(sample.node_ids[keep], sample.weights[keep])

    @staticmethod
    def _boundary_query_sample(
        data: GraphData,
        mask: np.ndarray,
        connected_mask: np.ndarray,
        prior: PriorResult,
        limit: int,
        fallback: QuerySample,
    ) -> QuerySample:
        eligible = np.flatnonzero(mask & connected_mask & data.labeled_mask)
        order = eligible[
            np.argsort(
                np.abs(prior.posterior_logit[eligible] - prior.boundary_logit),
                kind="stable",
            )
        ]
        selected = order[:limit] if limit > 0 else order
        labels = data.y[selected]
        if len(selected) < 4 or (labels == 1).sum() < 2 or (labels == 0).sum() < 2:
            return fallback
        return QuerySample(selected.astype(np.int64), np.ones(len(selected), dtype=np.float32))

    def _scheduled_test_queries(
        self, data: GraphData, graph: GraphIndex, prior: PriorResult
    ) -> np.ndarray:
        return self._scheduled_queries(
            data,
            graph,
            prior,
            data.test_mask,
            self.config.evaluation.query_node_limit,
        )

    def _scheduled_queries(
        self,
        data: GraphData,
        graph: GraphIndex,
        prior: PriorResult,
        mask: np.ndarray,
        limit: int,
    ) -> np.ndarray:
        eligible = np.flatnonzero(mask & (graph.total_degree > 0))
        scheduler = self.config.evaluation.query_scheduler
        if scheduler == "audited_boundary":
            order = eligible[np.argsort(-prior.query_priority[eligible])]
        elif scheduler == "boundary_band":
            distance = np.abs(prior.posterior_logit[eligible] - prior.boundary_logit)
            order = eligible[np.lexsort((-prior.probability[eligible], distance))]
        elif scheduler == "high_risk":
            order = eligible[np.argsort(-prior.probability[eligible])]
        elif scheduler == "rank_boundary_mixture":
            rankings = [
                eligible[np.argsort(-prior.probability[eligible], kind="stable")],
                eligible[
                    np.argsort(
                        np.abs(prior.posterior_logit[eligible] - prior.boundary_logit),
                        kind="stable",
                    )
                ],
                eligible[np.argsort(-prior.query_priority[eligible], kind="stable")],
            ]
            target = len(eligible) if limit <= 0 else min(int(limit), len(eligible))
            selected: list[int] = []
            seen: set[int] = set()
            cursors = [0] * len(rankings)
            while len(selected) < target:
                changed = False
                for idx, ranking in enumerate(rankings):
                    while cursors[idx] < len(ranking):
                        node = int(ranking[cursors[idx]])
                        cursors[idx] += 1
                        if node in seen:
                            continue
                        seen.add(node)
                        selected.append(node)
                        changed = True
                        break
                    if len(selected) >= target:
                        break
                if not changed:
                    break
            return np.asarray(selected, dtype=np.int64)
        elif scheduler == "stage3_rank_boundary_mixture":
            if self.external_query_scores is None:
                raise ValueError("stage3_rank_boundary_mixture requires external_query_scores")
            external = self.external_query_scores[eligible]
            finite = np.isfinite(external)
            eligible = eligible[finite]
            external = external[finite]
            if not len(eligible):
                return np.empty(0, dtype=np.int64)
            target = len(eligible) if limit <= 0 else min(int(limit), len(eligible))
            alert_k = max(
                1,
                int(np.ceil(len(eligible) * self.config.evaluation.recall_k_rate)),
            )
            external_order = np.argsort(-external, kind="stable")
            boundary_score = float(
                external[external_order[min(alert_k - 1, len(external_order) - 1)]]
            )
            rankings = [
                eligible[np.argsort(np.abs(external - boundary_score), kind="stable")],
                eligible[external_order],
                eligible[
                    np.argsort(
                        -np.abs(logit(external) - prior.posterior_logit[eligible]),
                        kind="stable",
                    )
                ],
            ]
            quotas = [
                int(np.ceil(target * 0.5)),
                int(np.ceil(target * 0.25)),
                target,
            ]
            selected: list[int] = []
            seen: set[int] = set()
            for ranking, quota in zip(rankings, quotas):
                take = min(quota, target - len(selected))
                added = 0
                for node in ranking:
                    value = int(node)
                    if value in seen:
                        continue
                    seen.add(value)
                    selected.append(value)
                    added += 1
                    if added >= take or len(selected) >= target:
                        break
                if len(selected) >= target:
                    break
            return np.asarray(selected, dtype=np.int64)
        else:
            raise ValueError(f"Unknown query scheduler: {scheduler}")
        return order[:limit] if limit > 0 else order

    @staticmethod
    def _load_external_query_scores(
        path: str,
        key: str,
        num_nodes: int,
    ) -> np.ndarray:
        source = Path(path).expanduser().resolve()
        raw = np.load(source)
        if key not in raw:
            raise KeyError(f"{source} does not contain score key {key}")
        values = np.asarray(raw[key], dtype=np.float64).reshape(-1)
        if "node_ids" in raw:
            nodes = np.asarray(raw["node_ids"], dtype=np.int64).reshape(-1)
            if len(nodes) != len(values):
                raise ValueError("external node_ids and scores are not aligned")
            result = np.full(num_nodes, np.nan, dtype=np.float64)
            result[nodes] = values
            return result
        if len(values) != num_nodes:
            raise ValueError(f"external scores have {len(values)} rows for {num_nodes} nodes")
        return values

    def _calibrate_transport_scales(
        self,
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        prior: PriorResult,
        selector: CounterfactualConsensusSelector,
        calibration_queries: np.ndarray,
    ) -> dict[str, Any]:
        mode = self.config.navigator.transport_scale_calibration
        if mode not in {"validation_ap", "temporal_minimax"}:
            raise ValueError(f"Unknown transport_scale_calibration mode: {mode}")
        if len(calibration_queries) == 0:
            raise ValueError("Transport scale calibration requires validation queries")

        runner = PolicyRunner(
            data,
            builder,
            evidence,
            prior.probability,
            prior.posterior_logit,
            prior.boundary_logit,
            self.config.navigator,
            value_model=None,
            boundary_value_model=None,
            consensus_selector=selector,
            seed=self.seed + 104729,
        )
        trajectories = [
            runner.run(int(query), "consensus_transport_fixed") for query in calibration_queries
        ]
        base_logit = prior.posterior_logit[calibration_queries].astype(np.float64)
        up_unit = np.zeros(len(trajectories), dtype=np.float64)
        down_unit = np.zeros(len(trajectories), dtype=np.float64)
        for row, trajectory in enumerate(trajectories):
            for step in trajectory.ledger:
                coefficient = float(step.transport_coefficient)
                gate = float(step.transport_response_gate)
                if not np.isfinite(gate):
                    gate = 1.0
                unit = (
                    coefficient
                    * abs(float(step.raw_posterior_after) - float(step.raw_posterior_before))
                    * gate
                )
                if coefficient >= 0.0:
                    up_unit[row] += unit
                else:
                    down_unit[row] += unit

        valid_idx = np.flatnonzero(data.valid_mask)
        valid_labels = data.y[valid_idx]
        query_positions = np.searchsorted(valid_idx, calibration_queries)
        if not np.array_equal(valid_idx[query_positions], calibration_queries):
            raise ValueError("Calibration queries must be a subset of valid_mask")
        base_scores = prior.probability[valid_idx].astype(np.float64)
        prior_valid_ap = float(
            evaluate_binary(
                valid_labels,
                base_scores,
                self.config.evaluation.recall_k_rate,
            )["ap"]
        )
        valid_time = data.node_timestamp[valid_idx]
        unique_time = np.unique(valid_time)
        time_groups = (
            [group for group in np.array_split(unique_time, 8) if len(group)]
            if len(unique_time) > 8
            else [[value] for value in unique_time]
        )
        temporal_windows: list[tuple[np.ndarray, float]] = []
        for group in time_groups:
            take = np.isin(valid_time, group)
            window_labels = valid_labels[take]
            if int(np.sum(window_labels == 1)) < 2 or int(np.sum(window_labels == 0)) < 2:
                continue
            window_prior_ap = float(
                evaluate_binary(
                    window_labels,
                    base_scores[take],
                    self.config.evaluation.recall_k_rate,
                )["ap"]
            )
            temporal_windows.append((take, window_prior_ap))
        labels = data.y[calibration_queries]
        label_sign = 2.0 * labels.astype(np.float64) - 1.0
        grid = sorted(
            {
                float(value)
                for value in self.config.navigator.transport_scale_grid
                if np.isfinite(value) and float(value) > 0.0
            }
            | {
                float(self.config.navigator.transport_up_scale),
                float(self.config.navigator.transport_down_scale),
            }
        )
        if not grid:
            raise ValueError("transport_scale_grid must contain a positive value")
        minimum_progress = float(self.config.navigator.transport_calibration_min_class_progress)
        curve: list[dict[str, float | bool]] = []
        best: tuple[float, ...] | None = None
        best_pair = (
            float(self.config.navigator.transport_up_scale),
            float(self.config.navigator.transport_down_scale),
        )
        for up_scale in grid:
            for down_scale in grid:
                final_logit = base_logit + up_scale * up_unit + down_scale * down_unit
                signed_progress = label_sign * (final_logit - base_logit)
                class_progress: dict[int, float] = {}
                for label in (0, 1):
                    take = labels == label
                    class_progress[label] = (
                        float(signed_progress[take].mean()) if np.any(take) else float("nan")
                    )
                feasible = all(
                    np.isfinite(class_progress[label]) and class_progress[label] >= minimum_progress
                    for label in (0, 1)
                )
                scores = base_scores.copy()
                scores[query_positions] = sigmoid(final_logit)
                ap = float(
                    evaluate_binary(
                        valid_labels,
                        scores,
                        self.config.evaluation.recall_k_rate,
                    )["ap"]
                )
                worst_progress = min(class_progress.values())
                balanced_progress = 0.5 * sum(class_progress.values())
                window_deltas = [
                    float(
                        evaluate_binary(
                            valid_labels[take],
                            scores[take],
                            self.config.evaluation.recall_k_rate,
                        )["ap"]
                        - window_prior_ap
                    )
                    for take, window_prior_ap in temporal_windows
                ]
                worst_window_delta = min(window_deltas) if window_deltas else ap - prior_valid_ap
                mean_window_delta = (
                    float(np.mean(window_deltas)) if window_deltas else ap - prior_valid_ap
                )
                curve.append(
                    {
                        "up_scale": up_scale,
                        "down_scale": down_scale,
                        "valid_ap": ap,
                        "fraud_progress": class_progress[1],
                        "normal_progress": class_progress[0],
                        "worst_window_delta_ap": worst_window_delta,
                        "mean_window_delta_ap": mean_window_delta,
                        "feasible": feasible,
                    }
                )
                if not feasible:
                    continue
                if mode == "temporal_minimax":
                    objective = (
                        worst_window_delta,
                        mean_window_delta,
                        ap,
                        worst_progress,
                        balanced_progress,
                        -abs(up_scale - 1.0) - abs(down_scale - 1.0),
                    )
                else:
                    objective = (
                        ap,
                        worst_progress,
                        balanced_progress,
                        -abs(up_scale - 1.0) - abs(down_scale - 1.0),
                    )
                if best is None or objective > best:
                    best = objective
                    best_pair = (up_scale, down_scale)

        fallback = best is None
        self.config.navigator.transport_up_scale = best_pair[0]
        self.config.navigator.transport_down_scale = best_pair[1]
        selected = next(
            item
            for item in curve
            if item["up_scale"] == best_pair[0] and item["down_scale"] == best_pair[1]
        )
        return {
            "mode": mode,
            "validation_queries": int(len(calibration_queries)),
            "validation_fraud_queries": int(np.sum(labels == 1)),
            "temporal_window_count": int(len(temporal_windows)),
            "prior_valid_ap": prior_valid_ap,
            "selected_up_scale": best_pair[0],
            "selected_down_scale": best_pair[1],
            "selected_valid_ap": selected["valid_ap"],
            "selected_fraud_progress": selected["fraud_progress"],
            "selected_normal_progress": selected["normal_progress"],
            "selected_worst_window_delta_ap": selected["worst_window_delta_ap"],
            "selected_mean_window_delta_ap": selected["mean_window_delta_ap"],
            "fallback_to_configured_scales": fallback,
            "curve": curve,
        }

    def _evaluate_policy(
        self,
        data: GraphData,
        runner: PolicyRunner,
        policy: str,
        scheduled_queries: np.ndarray,
    ) -> tuple[dict[str, Any], list[EvidenceTrajectory], np.ndarray]:
        trajectories = [runner.run(int(query), policy) for query in scheduled_queries]
        scores = runner.prior_probability.astype(np.float32).copy()
        for trajectory in trajectories:
            scores[trajectory.query] = float(sigmoid(trajectory.final_logit))
        prediction = evaluate_binary(
            data.y[data.test_mask], scores[data.test_mask], self.config.evaluation.recall_k_rate
        )
        test_idx = np.flatnonzero(data.test_mask)
        labels = data.y[test_idx]
        k = int(prediction["k"])
        prior_order = np.argsort(-runner.prior_probability[test_idx], kind="stable")[:k]
        final_order = np.argsort(-scores[test_idx], kind="stable")[:k]
        prior_top = np.zeros(len(test_idx), dtype=bool)
        final_top = np.zeros(len(test_idx), dtype=bool)
        prior_top[prior_order] = True
        final_top[final_order] = True
        movement = {
            "fraud_promoted_into_topk": int(np.sum((labels == 1) & ~prior_top & final_top)),
            "normal_demoted_from_topk": int(np.sum((labels == 0) & prior_top & ~final_top)),
            "fraud_demoted_from_topk": int(np.sum((labels == 1) & prior_top & ~final_top)),
            "normal_promoted_into_topk": int(np.sum((labels == 0) & ~prior_top & final_top)),
        }
        movement["net_correct_boundary_moves"] = int(
            movement["fraud_promoted_into_topk"]
            + movement["normal_demoted_from_topk"]
            - movement["fraud_demoted_from_topk"]
            - movement["normal_promoted_into_topk"]
        )
        trajectory_metrics = trajectories_summary(data, trajectories)
        mean_steps = float(trajectory_metrics["mean_steps"])
        prior_prediction = self.results["prior"]["calibrated"]
        total_test_positive = int((data.test_mask & (data.y == 1)).sum())
        scheduled_positive = int(sum(data.y[trajectory.query] == 1 for trajectory in trajectories))
        coverage = scheduled_positive / max(total_test_positive, 1)
        return (
            {
                "prediction": prediction,
                "trajectory": trajectory_metrics,
                "boundary_movement": movement,
                "efficiency": {
                    "ap_gain_per_step": float(
                        (prediction["ap"] - prior_prediction["ap"]) / max(mean_steps, 1e-12)
                    ),
                    "recall_gain_per_step": float(
                        (prediction[f"recall_at_{k}"] - prior_prediction[f"recall_at_{k}"])
                        / max(mean_steps, 1e-12)
                    ),
                },
                "scheduled_queries": len(scheduled_queries),
                "scheduled_test_positives": scheduled_positive,
                "test_positive_coverage": float(coverage),
                "query_scheduler": self.config.evaluation.query_scheduler,
            },
            trajectories,
            scores,
        )

    def _add_matched_budget_metrics(
        self,
        data: GraphData,
        policy_results: dict[str, Any],
        policy_trajectories: dict[str, list[EvidenceTrajectory]],
        prior_probability: np.ndarray,
    ) -> None:
        """Compare every policy after the same maximum number of evidence acquisitions."""
        steps = max(1, int(self.config.evaluation.matched_budget_steps))
        test_idx = np.flatnonzero(data.test_mask)
        for policy, trajectories in policy_trajectories.items():
            scores = prior_probability.astype(np.float32).copy()
            if trajectories:
                # runner is deliberately not passed into this helper; each ledger stores
                # the exact posterior after every acquired prefix.
                for trajectory in trajectories:
                    if trajectory.ledger:
                        index = min(steps, len(trajectory.ledger)) - 1
                        scores[trajectory.query] = float(
                            sigmoid(trajectory.ledger[index].posterior_after)
                        )
            if not trajectories:
                continue
            policy_results[policy]["matched_budget"] = {
                "steps": steps,
                "prediction": evaluate_binary(
                    data.y[test_idx], scores[test_idx], self.config.evaluation.recall_k_rate
                ),
            }

    @staticmethod
    def _empty_state_invariant(
        data: GraphData,
        builder: EvidenceFeatureBuilder,
        evidence: EvidencePosteriorModel,
        prior: PriorResult,
    ) -> float:
        nodes = np.flatnonzero(data.train_mask)[:64]
        states = np.zeros((len(nodes), builder.state_dim), dtype=np.float32)
        sequences = np.zeros(
            (len(nodes), evidence.config.rollout_steps, builder.observation_dim), dtype=np.float32
        )
        posterior = evidence.predict_batch(
            data.x[nodes], states, prior.posterior_logit[nodes], sequences
        )
        return float(np.max(np.abs(posterior - prior.posterior_logit[nodes])))

    def _save_scores(self, data: GraphData, scores: dict[str, np.ndarray]) -> None:
        self._save_scores_for_mask(data, data.test_mask, scores, "test_scores.csv")

    def _save_scores_for_mask(
        self,
        data: GraphData,
        mask: np.ndarray,
        scores: dict[str, np.ndarray],
        filename: str,
    ) -> None:
        idx = np.flatnonzero(mask)
        frame = pd.DataFrame({"node_id": idx, "label": data.y[idx]})
        for name, values in scores.items():
            frame[name] = values[idx]
        frame.to_csv(self.output_dir / filename, index=False)

    def _save_trajectories(self, policy: str, trajectories: list[EvidenceTrajectory]) -> None:
        with (self.output_dir / f"trajectories_{policy}.jsonl").open(
            "w", encoding="utf-8"
        ) as handle:
            for trajectory in trajectories:
                handle.write(
                    json.dumps(_json_safe(trajectory.to_dict()), ensure_ascii=False) + "\n"
                )

    def _go_no_go(self) -> dict[str, Any]:
        navigation = self.results.get("navigation_effect", {})
        core = self.results.get("dynamic_core", {})
        proposed_policy = self.config.evaluation.proposed_policy
        policies = self.results.get("navigation_policies", {})
        if proposed_policy not in policies:
            proposed_policy = "decision_value"
        proposed = policies.get(proposed_policy, {})
        signed = proposed.get("trajectory", {}).get("mean_signed_evidence_progress", float("nan"))
        balanced_signed = proposed.get("trajectory", {}).get(
            "balanced_mean_signed_progress", float("nan")
        )
        fraud_signed = proposed.get("trajectory", {}).get(
            "fraud_mean_signed_progress", float("nan")
        )
        normal_signed = proposed.get("trajectory", {}).get(
            "normal_mean_signed_progress", float("nan")
        )
        queried_positives = proposed.get("trajectory", {}).get("queried_positives", 0)
        delta_random = navigation.get(
            "delta_ap_vs_random_matched", navigation.get("delta_ap_vs_random")
        )
        delta_risk = navigation.get(
            "delta_ap_vs_risk_greedy_matched",
            navigation.get("delta_ap_vs_risk_greedy"),
        )
        enough_positive_support = queried_positives >= self.config.evaluation.min_queried_positives
        training_key = (
            "consensus_selector_training"
            if is_consensus_policy(proposed_policy)
            else (
                "boundary_core_training"
                if proposed_policy.startswith("boundary_core")
                else "navigator_training"
            )
        )
        enough_navigation_rows = (
            self.results.get(training_key, {}).get("training_rows", 0)
            >= self.config.evaluation.min_navigator_rows
        )
        enough_core_cases = (
            core.get("nontrivial_core_count", 0) >= self.config.evaluation.min_core_cases
        )
        beats_random = bool(
            delta_random is not None and delta_random >= self.config.evaluation.min_ap_gain
        )
        beats_risk = bool(
            delta_risk is not None and delta_risk >= self.config.evaluation.min_ap_gain
        )
        net_boundary_moves = proposed.get("boundary_movement", {}).get(
            "net_correct_boundary_moves", 0
        )
        positive_boundary_moves = net_boundary_moves > 0
        return {
            "proposed_policy": proposed_policy,
            "positive_overall_signed_evidence_progress": bool(np.isfinite(signed) and signed > 0.0),
            "positive_balanced_signed_evidence_progress": bool(
                np.isfinite(balanced_signed) and balanced_signed > 0.0
            ),
            "positive_signed_evidence_progress": bool(
                np.isfinite(fraud_signed)
                and np.isfinite(normal_signed)
                and fraud_signed > 0.0
                and normal_signed > 0.0
            ),
            "navigation_beats_random_ap": beats_random,
            "navigation_beats_risk_greedy_ap": beats_risk,
            "positive_net_boundary_moves": positive_boundary_moves,
            "core_counterfactually_necessary": bool(
                core.get("core_more_necessary_than_noncore", False)
            ),
            "enough_queried_positives": enough_positive_support,
            "enough_navigator_training_rows": enough_navigation_rows,
            "enough_nontrivial_core_cases": enough_core_cases,
            "retain_core_claim": bool(
                np.isfinite(balanced_signed)
                and balanced_signed > 0.0
                and np.isfinite(fraud_signed)
                and fraud_signed > 0.0
                and np.isfinite(normal_signed)
                and normal_signed > 0.0
                and beats_random
                and beats_risk
                and positive_boundary_moves
                and core.get("core_more_necessary_than_noncore", False)
                and enough_positive_support
                and enough_navigation_rows
                and enough_core_cases
            ),
        }

    def _finish(self, started: float) -> dict[str, Any]:
        self.results["runtime_seconds"] = time.time() - started
        safe = _json_safe(self.results)
        with (self.output_dir / "experiment_results.json").open("w", encoding="utf-8") as handle:
            json.dump(safe, handle, ensure_ascii=False, indent=2)
        return safe
