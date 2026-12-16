# Algorithm 1 and the archived results

[Overview](../README.md) · [Experiment map](experiments.md) · [Implementation](../evicore/core.py) · [Regression tests](../tests/test_review.py)

## Why the repository requires an explicit choice

Section 4.2 and Algorithm 1 define a failed ledger as one whose full response misses the margin of 0.25. The archived extractor left the full index list in place on failure. The controller interpreted a nonempty index list as availability. This also marked an empty, sufficient core unavailable when the prior alone already supported the decision.

| State | `--routing archive` | `--routing paper` |
|---|---|---|
| Sufficient ledger, evidence retained | Retain selected indices | Same |
| Sufficient ledger, prior alone is enough and deletion leaves no indices | Unavailable, zero core increment | Available, zero core increment |
| Full ledger misses the margin | Retain the full list, so the core branch can act | Unavailable, clear the core and send the entire response to the residual |
| No actions | Unavailable | Unavailable |

In the paper profile the extractor writes `paper_fallback=true` on every core record. The [controller](../evicore/transfer/temporal_adaptive_bcct_matrix.py) uses the sufficiency flag for availability on processed rows. This changes the decomposed features before validation fitting, coverage-based trust, parameter selection and testing. Older archived ledgers without this field retain the original behavior. Both modes keep the historical search and tie handling described below.

For example, a prior of 0.00 and final logit of +0.10 at boundary 0.00 miss the margin. In the archived one-action example, the core and residual increments are (+0.10, 0.00). Algorithm 1 yields (0.00, +0.10). Both sum to +0.10. This is why conservation alone cannot verify fallback. The unit tests check availability and decomposition separately.

## What changes with the original controller held fixed?

The following is a **test-time sensitivity analysis**. It holds the archived queries, ordered actions, fitted regressors, validation trust factor and selected controller settings fixed. It rebuilds test features with the stated fallback. A new fit using `--routing paper` also changes validation features, so the last column below is not its training target.

| Test records over five seeds | Failed margin | Nonzero core update on failure | Sufficient and empty | Frozen AP | Archived Final AP | Test-only corrected AP |
|---|---:|---:|---:|---:|---:|---:|
| DGraphFin | 14,318 | 14,318 | 24,660 | 0.053423 | 0.054370 | 0.053582 |
| Elliptic | 884 | 882 | 10,817 | 0.784260 | 0.787272 | 0.787329 |
| T-Finance | 152 | 149 | 11,138 | 0.911179 | 0.917468 | 0.917484 |

Mean AP exceeds Frozen in the three rows, with 4/5, 5/5 and 5/5 positive differences. DGraphFin seed 43 declines. The DGraphFin net gain falls from 0.000947 to 0.000159. This is a material change. We withdraw the interpretation that margin-qualified cores retain 90.0% of ranking gain. The original tests of significance apply only to the archived scores. No three-dataset refit under this repository's paper profile is reported.

Table 4 evaluates responses before the affected ranking step. Table 5 measures size and removal effects only on valid cores requiring evidence. The failure pathway affects the full-pool ranking attribution in Table 6. See [per-seed counts](../results/runs.csv), [sensitivity estimates](../results/controller_replay.csv) and [the replay script](../scripts/check_archive.py).

## Additional implementation clarifications

- **Training counts.** Appendix B gives a navigator budget of 8,000 queries. The code subsamples from the evidence sample capped at 6,000. With eight negative examples per positive, 666 complete groups give 5,994 training queries in each archived run.
- **Candidate logging.** The original ledgers contain chosen actions, increments and transport coefficients. Reconstruct candidate lists from the original graph order and generator initialized with `seed + 1009 * query`. They are not stored verbatim. The first maximum in candidate order wins equal action scores. The exported final queue evaluator breaks score ties by ascending node ID.
- **Label use.** The historical search computes an oracle-regret diagnostic after selecting an action. The transfer feature vector omits it. The optional prefix checker masks test labels. The CPU example repeats training after flipping them. These checks cover the tested paths only.
- **Replaying decisions.** Checking a logged action against reconstructed candidates establishes eligibility. The fitted historical selectors are unavailable, and a later refit did not reproduce every choice. The replay evidence does not establish exact fresh-training reproducibility.
- **Folds.** Appendix A forms peer-based targets before validation folds. Held-out branch predictions are conditional on those shared targets. The paper profile changes fallback handling only. The original target construction is preserved.
