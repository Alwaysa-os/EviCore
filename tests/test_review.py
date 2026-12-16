import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evicore.config import CoreConfig, ExperimentConfig
from evicore.core import MinimalSufficientCoreExtractor
from evicore.transfer.temporal_adaptive_bcct_matrix import read_core_residuals
from scripts.bridge import example
from scripts.check_archive import corrected_row, evaluate
from scripts.verify_metrics import from_totals, metrics, rank_totals


class AuditTests(unittest.TestCase):
    def test_totals_exclude_rank_order(self):
        groups = dict(n=100, positives=2, groups=[[1, 1, 1], [4, 2, 1]])
        totals = rank_totals(groups)
        self.assertEqual(
            totals, dict(n=100, positives=2, precision_sum=1.5, pair_credit=194.5, hits=1)
        )
        self.assertEqual(from_totals(totals), (0.75, 194.5 / 196, 1.0))
        with self.assertRaises(AssertionError):
            from_totals(dict(totals, hits=2))

    def test_configs(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        for name in ["dgraphfin", "elliptic", "tfinance"]:
            selected = json.loads((root / name / "selected.json").read_text())
            for s in range(42, 47):
                cfg = ExperimentConfig.from_json(root / name / f"{s}.json")
                self.assertEqual(
                    (cfg.navigator.max_steps, cfg.navigator.max_candidates, cfg.evaluation.seed),
                    (2, 48, s),
                )
                self.assertEqual(cfg.core.confidence_margin, 0.25)
                self.assertEqual(cfg.evaluation.recall_k_rate, 0.01)
                self.assertEqual(
                    (cfg.evaluation.valid_query_node_limit, cfg.evaluation.query_node_limit),
                    {
                        "dgraphfin": (10000, 10000),
                        "elliptic": (2989, 3000),
                        "tfinance": (3000, 3000),
                    }[name],
                )
                self.assertEqual((cfg.evidence.max_candidates, cfg.evidence.rollout_steps), (32, 6))
                self.assertEqual(
                    (cfg.navigator.max_train_queries, cfg.evidence.max_train_queries), (8000, 6000)
                )
                self.assertEqual(
                    (
                        cfg.navigator.consensus_regret_weight,
                        cfg.navigator.consensus_action_reliability_weight,
                        cfg.navigator.transport_confidence_floor,
                        cfg.navigator.transport_confidence_power,
                        cfg.navigator.transport_conflict_scale,
                    ),
                    (0.25, 0.5, 0.95, 0.5, 0.0),
                )
                self.assertEqual(
                    (cfg.navigator.transport_up_scale, cfg.navigator.transport_down_scale),
                    (1.0, 1.0) if name == "tfinance" else (0.5, 1.5),
                )
                self.assertEqual(
                    selected[str(s)]["adaptation_mode"],
                    "transductive" if name == "dgraphfin" else "inductive",
                )

    def test_weak_bridge(self):
        bridge, independent = example(1), example(0)
        self.assertEqual(bridge.core_indices, [0, 1])
        self.assertEqual(independent.core_indices, [1])
        self.assertAlmostEqual(bridge.full_logit, independent.full_logit)
        self.assertAlmostEqual(bridge.core_logit, 0.45)
        self.assertAlmostEqual(independent.core_logit, 0.40)

    def test_grouped_tie_at_queue_boundary(self):
        counts = dict(n=3, positives=1, groups=[[2, 2, 1]], cut_positive=1)
        self.assertEqual(metrics(counts), (0.5, 0.75, 1.0))
        counts["cut_positive"] = 0
        self.assertEqual(metrics(counts), (0.5, 0.75, 0.0))

    def test_fallback_difference(self):
        t = SimpleNamespace(query=3, prior_logit=0.0, boundary_logit=0.0, ledger=[object()])
        extractor = MinimalSufficientCoreExtractor(None, None, None, None, CoreConfig())
        with patch.object(
            extractor, "posterior_for_indices", side_effect=lambda t, idx: 0.1 if idx else 0.0
        ):
            historical = extractor.extract(t).to_dict()
        self.assertFalse(historical["sufficient"])
        self.assertEqual(historical["core_indices"], [0])
        trace = dict(query=3, ledger=[{}], prior_logit=0.0, final_logit=0.1)
        data = dict(y=[0], queried=[True], node=[3], delta=[0.1])
        with tempfile.TemporaryDirectory() as tmp:
            log, core = Path(tmp) / "log", Path(tmp) / "core"
            log.write_text(json.dumps(trace))
            for row, expected in [
                (historical, (0.1, 0.0)),
                (corrected_row(historical, trace), (0.0, 0.1)),
            ]:
                core.write_text(json.dumps(row))
                r = read_core_residuals(data, log, core)
                self.assertEqual((r["core_residual"][0], r["noncore_residual"][0]), expected)
        valid_empty = dict(
            historical, sufficient=True, core_indices=[], core_size=0, core_logit=0.0
        )
        corrected = corrected_row(valid_empty, trace)
        self.assertTrue(corrected["sufficient"] and corrected["paper_fallback"])
        self.assertEqual(corrected["core_indices"], [])
        extractor.config.paper_fallback = True
        with patch.object(
            extractor, "posterior_for_indices", side_effect=lambda t, idx: 0.1 if idx else 0.0
        ):
            self.assertEqual(extractor.extract(t).to_dict(), corrected_row(historical, trace))

    def test_available_empty_core(self):
        data = dict(y=[0], queried=[True], node=[3], delta=[0.1])
        with tempfile.TemporaryDirectory() as tmp:
            log, core = Path(tmp) / "log", Path(tmp) / "core"
            log.write_text(json.dumps(dict(query=3, prior_logit=0.7)))
            for enough in (True, False):
                core.write_text(
                    json.dumps(
                        dict(
                            query=3,
                            core_indices=[],
                            core_logit=0.7,
                            sufficient=enough,
                            paper_fallback=True,
                        )
                    )
                )
                r = read_core_residuals(data, log, core)
                self.assertEqual(r["core_available"][0], float(enough))
                self.assertEqual(r["core_residual"][0], 0.0)
                self.assertEqual(r["noncore_residual"][0], 0.1)

    def test_tied_scores(self):
        a = dict(node_id=np.array([3, 1, 2]), y=np.array([0, 1, 0]))
        for k in ("bcct", "base", "core_only", "no_core"):
            a[k] = np.array([0.7, 0.7, 0.1])
        m = evaluate(a)["bcct"]
        self.assertEqual(m, dict(ap=0.5, auc=0.75, p_at_1pct=1.0))
