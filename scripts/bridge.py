"""An illustrative two-action example using the actual Algorithm 1 extractor."""

from types import SimpleNamespace

import numpy as np

from evicore.config import CoreConfig
from evicore.core import MinimalSufficientCoreExtractor
from evicore.data import Action
from evicore.navigator import EvidenceTrajectory, LedgerStep


def example(second_source):
    # A deterministic additive toy response isolates connectivity from network fitting.
    prior = -0.30
    builder = SimpleNamespace(
        summarize=np.sum, pad_sequence=lambda observations, steps: observations
    )
    model = SimpleNamespace(
        config=SimpleNamespace(rollout_steps=2), posterior=lambda x, total, z, sequence: z + total
    )
    extractor = MinimalSufficientCoreExtractor(
        SimpleNamespace(x=np.zeros((3, 1))),
        builder,
        model,
        np.array([prior]),
        CoreConfig(confidence_margin=0.25, paper_fallback=True),
    )
    trace = EvidenceTrajectory(0, "consensus_transport_fixed", prior, prior, 0.0)
    for index, (source, increment) in enumerate(((0, 0.05), (second_source, 0.70))):
        action = Action(index, source, index + 1, index, 0, 1 + source)
        trace.ledger.append(
            LedgerStep(
                step=index,
                action=action,
                observation=np.array([increment]),
                posterior_before=trace.final_logit,
                posterior_after=trace.final_logit + increment,
                evidence_increment=increment,
                entropy_reduction=0.0,
                predicted_value=0.0,
                acquisition_cost=0.0,
                transport_coefficient=0.0,
                transport_update_mode="certified_residual",
            )
        )
        trace.final_logit += increment
    return extractor.extract(trace)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks are enabled.")
    for source, topology, expected in [(1, "0 -> 1 -> 2", [0, 1]), (0, "0 -> 1, 0 -> 2", [1])]:
        core = example(source)
        assert core.sufficient and core.evidence_required and core.core_indices == expected
        assert np.isclose(core.full_logit, 0.45) and np.isclose(
            core.core_logit, 0.45 if source else 0.40
        )
        print(
            f"{topology:16} full {core.full_logit:+.2f}   core {core.core_logit:+.2f}   retained {core.core_indices}"
        )
