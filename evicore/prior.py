from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .config import PriorConfig
from .metrics import logit


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    weights = np.ones(len(y), dtype=np.float64)
    weights[y == 1] = len(y) / (2.0 * n_pos)
    weights[y == 0] = len(y) / (2.0 * n_neg)
    return weights


@dataclass
class PriorResult:
    raw_probability: np.ndarray
    probability: np.ndarray
    posterior_logit: np.ndarray
    fold_std: np.ndarray
    uncertainty: np.ndarray
    predicted_error: np.ndarray
    reliability: np.ndarray
    query_priority: np.ndarray
    boundary_logit: float
    oof_train_probability: np.ndarray


class CrossFittedPrior:
    """S1 prior plus an S2 auditor; graph features are deliberately excluded."""

    def __init__(self, config: PriorConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        self.fold_models: list[HistGradientBoostingClassifier] = []
        self.calibrator: LogisticRegression | None = None
        self.audit_model: HistGradientBoostingRegressor | None = None
        self.train_mean: np.ndarray | None = None
        self.train_scale: np.ndarray | None = None
        self.full_train_count = 0
        self.fit_train_count = 0

    def _new_model(self, random_state: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            learning_rate=self.config.learning_rate,
            max_iter=self.config.max_iter,
            max_leaf_nodes=self.config.max_leaf_nodes,
            min_samples_leaf=self.config.min_samples_leaf,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=random_state,
        )

    def fit_predict(self, x: np.ndarray, y: np.ndarray, train_mask: np.ndarray) -> PriorResult:
        full_train_idx = np.flatnonzero(train_mask & ((y == 0) | (y == 1)))
        self.full_train_count = int(len(full_train_idx))
        train_idx = full_train_idx
        limit = int(self.config.max_train_samples)
        if limit > 0 and len(train_idx) > limit:
            positives = train_idx[y[train_idx] == 1]
            negatives = train_idx[y[train_idx] == 0]
            if len(positives) >= limit:
                raise ValueError(
                    "max_train_samples must exceed the number of positive training nodes"
                )
            rng = np.random.default_rng(self.seed + 7919)
            negative_limit = min(len(negatives), limit - len(positives))
            sampled_negative = rng.choice(negatives, size=negative_limit, replace=False)
            train_idx = np.sort(np.concatenate([positives, sampled_negative]).astype(np.int64))
        self.fit_train_count = int(len(train_idx))
        y_train = y[train_idx]
        positives = int((y_train == 1).sum())
        folds = min(self.config.folds, positives, int((y_train == 0).sum()))
        if folds < 2:
            raise ValueError(
                "At least two examples from each class are required for OOF prior fitting"
            )

        self.train_mean = x[train_idx].mean(axis=0)
        self.train_scale = np.maximum(x[train_idx].std(axis=0), 1e-4)
        oof = np.zeros(len(train_idx), dtype=np.float64)
        all_fold_predictions = []
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.seed)
        self.fold_models.clear()

        for fold, (fit_local, hold_local) in enumerate(splitter.split(train_idx, y_train)):
            fit_idx = train_idx[fit_local]
            hold_idx = train_idx[hold_local]
            model = self._new_model(self.seed + fold)
            model.fit(x[fit_idx], y[fit_idx], sample_weight=_balanced_weights(y[fit_idx]))
            oof[hold_local] = model.predict_proba(x[hold_idx])[:, 1]
            all_fold_predictions.append(model.predict_proba(x)[:, 1])
            self.fold_models.append(model)

        fold_matrix = np.stack(all_fold_predictions, axis=0)
        raw_probability = fold_matrix.mean(axis=0)
        raw_probability[train_idx] = oof
        fold_std = fold_matrix.std(axis=0)

        self.calibrator = LogisticRegression(C=10.0, solver="lbfgs", max_iter=300)
        self.calibrator.fit(logit(oof).reshape(-1, 1), y_train)
        probability = self.calibrator.predict_proba(logit(raw_probability).reshape(-1, 1))[:, 1]
        oof_calibrated = self.calibrator.predict_proba(logit(oof).reshape(-1, 1))[:, 1]
        probability[train_idx] = oof_calibrated
        posterior_logit = logit(probability)

        alert_count = max(1, int(np.ceil(len(full_train_idx) * self.config.alert_rate)))
        boundary_logit = float(
            np.partition(posterior_logit[full_train_idx], -alert_count)[-alert_count]
        )
        audit_features = self._audit_features(
            x, probability, fold_std, posterior_logit, boundary_logit
        )
        audit_target = np.abs(y_train.astype(np.float64) - oof_calibrated)
        self.audit_model = HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=max(20, self.config.min_samples_leaf),
            l2_regularization=1.0,
            early_stopping=False,
            random_state=self.seed,
        )
        self.audit_model.fit(audit_features[train_idx], audit_target)
        predicted_error = np.clip(self.audit_model.predict(audit_features), 0.0, 1.0)
        entropy = -(
            probability * np.log(probability + 1e-8)
            + (1 - probability) * np.log(1 - probability + 1e-8)
        )
        entropy /= np.log(2.0)
        std_scale = max(float(np.quantile(fold_std[train_idx], 0.95)), 1e-6)
        uncertainty = np.clip(0.5 * entropy + 0.5 * fold_std / std_scale, 0.0, 1.0)
        reliability = 1.0 - predicted_error
        boundary_distance = np.abs(posterior_logit - boundary_logit)
        query_priority = (predicted_error + uncertainty) / (0.25 + boundary_distance)

        return PriorResult(
            raw_probability=raw_probability.astype(np.float32),
            probability=probability.astype(np.float32),
            posterior_logit=posterior_logit.astype(np.float32),
            fold_std=fold_std.astype(np.float32),
            uncertainty=uncertainty.astype(np.float32),
            predicted_error=predicted_error.astype(np.float32),
            reliability=reliability.astype(np.float32),
            query_priority=query_priority.astype(np.float32),
            boundary_logit=boundary_logit,
            oof_train_probability=oof_calibrated.astype(np.float32),
        )

    def _audit_features(
        self,
        x: np.ndarray,
        probability: np.ndarray,
        fold_std: np.ndarray,
        posterior_logit: np.ndarray,
        boundary_logit: float,
    ) -> np.ndarray:
        if self.train_mean is None or self.train_scale is None:
            raise RuntimeError("Prior statistics are unavailable")
        standardized = (x - self.train_mean) / self.train_scale
        outlier = np.sqrt(np.mean(np.square(np.clip(standardized, -10.0, 10.0)), axis=1))
        entropy = -(
            probability * np.log(probability + 1e-8)
            + (1 - probability) * np.log(1 - probability + 1e-8)
        )
        return np.column_stack(
            [
                probability,
                entropy,
                fold_std,
                np.abs(posterior_logit - boundary_logit),
                outlier,
            ]
        ).astype(np.float32)


def audit_error_lift(
    y: np.ndarray, probability: np.ndarray, predicted_error: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {
            "top_error_rate": float("nan"),
            "overall_error_rate": float("nan"),
            "error_lift": float("nan"),
        }
    errors = ((probability[idx] >= 0.5).astype(np.int64) != y[idx]).astype(np.float64)
    top_n = max(1, len(idx) // 5)
    top = idx[np.argsort(-predicted_error[idx])[:top_n]]
    top_error = float(((probability[top] >= 0.5).astype(np.int64) != y[top]).mean())
    overall = float(errors.mean())
    return {
        "top_error_rate": top_error,
        "overall_error_rate": overall,
        "error_lift": float(top_error / max(overall, 1e-8)),
    }
