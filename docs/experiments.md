# From the paper to the code

[Overview](../README.md) · [Data](data.md) · [Routing](routing.md)

## 1. Acquisition under a fixed budget

The budget counts **accepted actions**. Each of the two steps can evaluate up to 48 candidates, so a query may require up to 96 candidate evaluations. The search stops early if the connected frontier is empty.

| Paper quantity | Where to inspect it | What to check |
|---|---|---|
| Section 4.1, candidate regret | [`CounterfactualConsensusSelector.score_actions`](../evicore/navigator.py) | For each hypothesized class, subtract the candidate gain from the best gain on the same frontier. The reported rule gives worst-case regret weight 0.25. |
| Section 4.1, calibrated selection | [`PolicyRunner.run`](../evicore/navigator.py) and [seed 42](../configs/dgraphfin/42.json) | The selector normalizes analytic utility and learned relative quality separately. The configured blend weights them equally. The chosen action extends the ledger. |
| Section 4.2, preservation | [`MinimalSufficientCoreExtractor.extract`](../evicore/core.py) | The prior boundary comes from training prior logits. The 0.25 logit margin applies on either side of that boundary. |
| Section 4.3, ranking transfer | [`read_core_residuals` and `apply_controller`](../evicore/transfer/temporal_adaptive_bcct_matrix.py) | The anchor cutoff comes from the pool being ranked. The core update changes the distance to this fixed cutoff. The residual cap uses the original anchor. |

The prior estimates risk from query features. The scheduler uses the frozen ranking and the prior to allocate inspections. On DGraphFin it draws about half the queries near the Top-1% boundary, one quarter from high scores and the rest from prior–anchor disagreement, removing overlaps. Accounts need a finite score and at least one relation.

[GraphIndex](../evicore/data.py) maintains candidate identities. [EvidenceFeatureBuilder](../evicore/representation.py) represents the inspected prefix. The [response network](../evicore/evidence.py) combines a recurrent encoder with query-conditioned attention. [CounterfactualConsensusSelector and PolicyRunner](../evicore/navigator.py) compare response quality under both class hypotheses and advance the connected frontier.

| Table 4 · DGraphFin | Random | Risk greedy | Response consensus |
|---|---:|---:|---:|
| AUC | 0.7350 ± 0.0040 | 0.7321 ± 0.0044 | **0.7385 ± 0.0027** |
| AP | 0.0366 ± 0.0021 | 0.0362 ± 0.0020 | **0.0375 ± 0.0017** |
| F1 at 1% | 0.0739 ± 0.0058 | 0.0753 ± 0.0043 | **0.0757 ± 0.0035** |
| Net correct boundary moves | 152.4 ± 23.6 | 158.0 ± 17.3 | **159.6 ± 14.3** |

![Figure 3. Each line connects one seed across three acquisition rules. The two paired AP differences are positive in all five runs.](navigation.png)

**Which output is Table 4?** Read `navigation_policies.consensus_action_fixed.prediction` in the upstream JSON. This is the raw response after selecting the actions. The core extractor and controller use `consensus_transport_fixed`, which applies the consistency gate. The configuration's `proposed_policy` and the generic `navigation_effect` follow this latter key. Using that field as the raw comparison would measure a different quantity. For all 50,000 DGraphFin query records, the two archived policies selected identical ordered action IDs. Their scores can differ.

## 2. Deletion and replay

Try `python -m scripts.bridge`. The fixed toy prior is −0.30, the boundary is zero, and the two increments are +0.05 and +0.70. Both ledgers end at +0.45. On the chain 0 → 1 → 2, dropping the first action disconnects the second, so the core keeps both. When both edges start at node 0, the second action alone reaches +0.40 and clears the margin. The same extractor runs in the benchmark. The illustrative response function is additive to isolate connectivity.

[Algorithm 1](../evicore/core.py) attempts deletions in ascending absolute-increment order. Removing a bridge cannot leave a disconnected descendant in the retained set. The replay uses the original acquisition order and recorded transport coefficients. A deletion must preserve both the side of the prior boundary and the minimum margin.

| Table 5 · DGraphFin | Denominator | Mean ± sample SD |
|---|---|---:|
| Full ledger size | Nonempty ledgers | 2.000 |
| Valid-core rate | Nonempty ledgers | 71.36% ± 3.27 pp |
| Retained size | Valid, nonempty core with insufficient prior | 1.191 ± 0.038 |
| Absolute logit change after removing core | Same restricted subset | 0.3615 ± 0.0848 |
| Absolute logit change after removing remainder | Same restricted subset | 0.0609 ± 0.0122 |

![Figure 4. Per-seed valid-core rates and the effects of removing retained versus remaining evidence.](core.png)

There are 35,682 valid ledgers among 50,000 nonempty records. The restricted subset has 735, 866, 1,070, 479 and 555 records in seed order. Average the five seed means equally. Pooling all 3,705 records would give a different estimate. The mean reduction is 40.5% and the ratio of mean removal effects is 5.9. These are replay diagnostics on that subset. They do not measure ranking gain attribution.

The bundled [diagnostics](../results/diagnostics.csv) contain seed-level data. To regenerate them from trusted DGraphFin archives, supply a directory containing `seed42/upstream` through `seed46/upstream` and a new CSV path.

```bash
python -m scripts.export_diagnostics outputs/archive/dgraphfin diagnostics_local.csv
```

This script reads policy metrics from the upstream results, compares action IDs in both ledgers and recomputes the removal statistics from core records. The published numerical checks refer to the original archives. Fresh fits need not match them exactly.

## 3. From responses to a ranked queue

[TA-BCCT](../evicore/transfer/temporal_adaptive_bcct_matrix.py) stands for Temporal-Adaptive Boundary-Contribution Core Transport. It constructs separate targets for the core and the remaining response. The historical procedure samples opposite-class validation peers before five-fold fitting, with up to 256 peers per class. The static, trajectory and joint Huber branches contribute 0.20, 0.35 and 0.45. Validation predictions select parameters using the composite objective in Appendix B. The regressors are then fitted on all validation query rows.

| Tables 6 and 12 | Export key | Definition | DGraphFin AP | Elliptic AP | T-Finance AP |
|---|---|---|---:|---:|---:|
| Frozen | `base` | Original anchor | 0.05342 | 0.78426 | 0.91118 |
| No-core | `no_core` | Zero core scale and trust, full response on the residual path | 0.05367 | 0.78652 | 0.91726 |
| Core-only | `core_only` | Zero residual scale | 0.05428 | 0.78499 | 0.91269 |
| Final | `bcct` | Core update followed by bounded residual repair | **0.05437** | **0.78727** | **0.91747** |

All four rows describe the **archived runs**. See [the routing note](routing.md) before interpreting the ablation. The 23.6% DGraphFin comparison in the submission uses the external TGAT reference of 0.0440. The paired improvement over the same frozen anchor is 0.000947 AP. These comparisons have different denominators.

## 4. Numerical verification and replay

Run `python -m scripts.verify_metrics` at the repository root. See the [result formats](../results/README.md) for what each file establishes.

| Paper location | Check | Inputs |
|---|---|---|
| Table 2, EviCore row | AP and ROC AUC, five-seed mean and sample SD | Per-run metric totals |
| Tables 4 and 5 | Navigation and deletion statistics | Per-seed aggregates |
| Table 6 | Four AP means per dataset and paired Final minus Frozen intervals | Per-run metric totals |
| Table 12 | 60 per-seed AP entries at printed precision | Per-run metric totals |
| Table 13, four variants | Top-1% queue precision and sample SD | Queue hits and pool sizes |
| Table 15, selected checks | Candidate membership, prefix responses, component conservation and fallback | Optional local graph, logs and checkpoints |

Use [check_actions](../scripts/check_actions.py) and [check_archive](../scripts/check_archive.py) for the last row. The [data guide](data.md) gives the archive layout. Candidate membership is a weaker condition than reproducing every original choice. The test-time correction freezes fitted weights and selection parameters.
