# Run configurations

Each directory contains five effective upstream configurations (`42.json` to `46.json`) and one `selected.json` with the archived transfer settings indexed by seed. Input paths are relative to the root. The CLI resolves the external score path from `--inputs` and sets the routing flag explicitly. It fits a new controller on validation. The fixed-controller check reads `selected.json` for the corresponding archived run.

| Parameter | DGraphFin | Elliptic | T-Finance |
|---|---:|---:|---:|
| Example | [42.json](dgraphfin/42.json) | [42.json](elliptic/42.json) | [42.json](tfinance/42.json) |
| Controller record | [selected.json](dgraphfin/selected.json) | [selected.json](elliptic/selected.json) | [selected.json](tfinance/selected.json) |
| Validation query cap | 10,000 | 2,989 | 3,000 |
| Test query cap | 10,000 | 3,000 | 3,000 |
| Inference actions / candidates per step | 2 / 48 | 2 / 48 | 2 / 48 |
| Upward / downward scale | 0.5 / 1.5 | 0.5 / 1.5 | 1.0 / 1.0 |
| Controller adaptation | Transductive | Inductive | Inductive |

| Paper quantity | JSON field | Value |
|---|---|---:|
| Prior folds | `prior.folds` | 3 |
| Training rollout length | `evidence.rollout_steps` | 6 |
| Training candidate cap | `evidence.max_candidates` | 32 |
| Candidate cap K | `navigator.max_candidates` | 48 |
| Accepted relations B | `navigator.max_steps` | 2 |
| Regret weight ω | `navigator.consensus_regret_weight` | 0.25 |
| Quality weight λq | `navigator.consensus_action_reliability_weight` | 0.50 |
| Confidence floor f₀ | `navigator.transport_confidence_floor` | 0.95 |
| Power γ | `navigator.transport_confidence_power` | 0.50 |
| Conflict scale ξ | `navigator.transport_conflict_scale` | 0 |
| Preservation margin m | `core.confidence_margin` | 0.25 |
| Queue fraction | `evaluation.recall_k_rate` | 0.01 |

See the [experiment map](../docs/experiments.md) for the raw and transported policy keys and the [routing note](../docs/routing.md) for effective training query counts. The synthetic demonstration derives a smaller configuration in memory. It never writes to these files.
