# Result files and verification scope

Run `python -m scripts.verify_metrics` from the [repository root](../README.md). It requires only Python 3.11 and the files here. The files contain aggregate derivatives of archived experiments. Training never reads these results. The optional archived controller check reads the historical selections in [configs](../configs/).

| File | Unit and provenance |
|---|---|
| [table_reference.json](table_reference.json) | Values at submission precision for Tables 2, 6, 12 and 13. Table 6 gains and paired interval endpoints are scaled by 1,000. |
| [metric_totals.json](metric_totals.json) | Dataset → variant → seed. Each record contains the pool size, positive count, AP numerator, AUC pair credit and number of positives in the review queue. |
| [diagnostics.csv](diagnostics.csv) | Five DGraphFin seeds. Navigation metrics come from the upstream records. Core sizes and removal changes were aggregated from the archived core logs by [export_diagnostics.py](../scripts/export_diagnostics.py). |
| [runs.csv](runs.csv) | One row per dataset and seed. `weights` counts response-network parameters. `anchor_model` and `selector` flag checkpoint presence in the local archive. `insufficient`, `active_failed` and `valid_empty` describe historical routing. |
| [action_replay.csv](action_replay.csv) | Local graph and response-network replay with masked test labels. `missing` counts logged actions absent from reconstructed candidate sets. `exhausted` counts shorter ledgers with no further eligible action. |
| [controller_replay.csv](controller_replay.csv) | Local controller replay. `*_replayed_ap` uses historical routing. `*_fallback_ap` applies a test-only routing correction. `*_max_error` compares archived and replayed probabilities. |
| [checkpoint_hashes.csv](checkpoint_hashes.csv) | SHA-256 digests of the archived anchor score, evidence network and controller for each of the 15 runs. These objects are not distributed here. |

## Metric definitions

For a score group containing positives, let p be its positive count, t the cumulative positives through that group, and r its last one-based rank. With P positives among N rows, the verifier uses these quantities.

| Metric | Stored numerator | Denominator |
|---|---|---|
| AP | `precision_sum` sums p × t / r over score groups | P |
| ROC AUC | `pair_credit` counts correctly ordered positive–negative pairs with half credit for ties | P × (N − P) |
| Precision at 1% | `hits` counts queue positives after breaking ties by ascending node ID | ⌈N / 100⌉ |

The published totals allow checks of normalization, rounding, means and paired differences. They omit the order of individual labels. Verifying the underlying ranks or the tie break requires additional inputs. For a score export, see [score-only evaluation](../docs/data.md#optional-archived-run-checks).

With the private grouped-rank file, run `python -m scripts.verify_metrics --rank-counts PATH.json.gz` to rebuild all 60 totals. Its nesting matches the totals file. Each leaf holds `n`, `positives`, and descending score groups `[end_rank, width, positive_count]` with at least one positive. A group spanning the queue boundary also needs `cut_positive`, the number of its positives included in the queue.

Mean and sample SD use seeds 42 through 46. Table 6 uses a two-sided paired Student t interval on five within-seed differences, with four degrees of freedom. Computation uses the unrounded per-run metrics.

## Local replay coverage

The authors checked 15 response networks and 15 transfer controllers containing 90 fitted regressors. All 159,991 chosen actions across 80,000 query records belonged to reconstructed candidate sets. The maximum absolute neural logit difference on recorded prefixes was 0.0007663, with 103 differences exceeding 0.0001. Nine T-Finance queries exhausted candidates before the second action.

For 45 controller outputs across three variants and 15 runs, replayed and saved-score AP agreed exactly. The maximum absolute per-node probability difference was below 0.000004799. The standalone verifier checks these summaries and the ranking arithmetic. Rerunning the underlying model checks requires the inputs listed in [the data guide](../docs/data.md).
