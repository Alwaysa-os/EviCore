# EviCore

This repository accompanies the paper **EviCore: Budgeted Relational Evidence Search for Fraud Ranking on Online Financial Platforms**.

Research artifact · Under double-blind review

[Run the checks](#quick-start) · [Data and training](docs/data.md) · [Paper-to-code map](docs/experiments.md) · [Implementation notes](docs/routing.md) · [Results](results/)

**If a system can follow just two relations, which should it choose?** A low-risk neighbor may be the only bridge to evidence that changes the decision. A high-risk neighbor may add little. EviCore scores how each candidate changes the response for the account under review. It records the selected actions, replays deletions to find which actions the decision needs, then uses the retained and residual responses to refine a frozen ranking.

![EviCore searches the connected frontier, removes dispensable actions by replay, and updates a frozen ranking in two stages.](docs/framework.png)

*Figure 2. The graph-free prior initializes each search. A separate frozen anchor ranks the full test pool.*

**Start with the [two-edge example](docs/experiments.md#2-deletion-and-replay)** to see why the same response increments can yield different evidence cores. For the reported results, [check the tables](#quick-start) and [compare the two routing profiles](docs/routing.md). The checks run without benchmark data. A new benchmark fit requires [prepared graph and anchor exports](docs/data.md).

## What the experiments isolate

| Decision | Mechanism | Evidence from DGraphFin, seeds 42–46 |
|---|---|---|
| **Where to look** | Compare changes in the target response under fraud and normality hypotheses. Score up to 48 candidates per step and accept up to two actions. | Before ranking transfer, consensus AP was **0.0375** versus **0.0366** for random and **0.0362** for risk greedy. It exceeded both controls in every seed ([Table 4](docs/experiments.md#1-acquisition-under-a-fixed-budget)). |
| **What to retain** | Delete a recorded relation only if the remaining actions stay connected and replay preserves decision direction and a 0.25 margin. | On 3,705 valid records requiring acquired evidence, the mean retained size was **1.191 of 2 actions** across seeds. Removing the core changed the logit about **5.9×** as much as removing the remainder. |
| **How to update a ranking** | Transfer the core response first, then bound the remaining adjustment near the review boundary. | The search covered **5.4%** of test accounts and **24.8%** of positives. In the archived runs, scores outside the query set stayed at the frozen anchor. |

The core is relative to the model, ledger and deletion order. It identifies evidence supporting a particular replayed decision. It does not establish fraud or causal responsibility.

## Quick start

Run from the repository root with Python 3.11.13 and assertions enabled. The first command uses only the Python standard library. The other commands use the [recorded package versions](requirements.txt). No benchmark files or pretrained weights are needed for these checks.

```bash
python -m scripts.verify_metrics
python -m scripts.bridge
python -m unittest discover -s tests -v
python -m scripts.smoke --routing paper
python -m scripts.smoke --routing archive
```

| Command | What a successful run establishes |
|---|---|
| `verify_metrics` | Recomputes AP, AUC and queue precision from [per-run totals](results/README.md). Checks 60 seed-level AP entries, 12 AP means, three paired intervals and 12 queue summaries. Aggregates the seed records for Tables 4 and 5. |
| `bridge` | Runs Algorithm 1 twice with the same two toy responses. The weaker relation survives only when it connects the query to the second relation. |
| `unittest` | Exercises candidate expansion, consensus scoring, deletion, residual routing, ranking ties and configuration consistency. |
| `smoke` | Trains the prior, response network, selector and transfer regressors on a 640-node CPU example. Prints examples from the ledger, then repeats with test labels flipped and checks that all actions and scores agree. |

## Results in the submitted paper

These are the archived runs. Table 2 reports mean ± sample standard deviation over five seeds. Frozen and Final share the same ranking anchor within each seed. The last column gives the paired AP difference from Table 6, in units of 0.001 AP.

| Dataset | Frozen AP | Final AP | Final ROC AUC | ΔAP × 1,000 [95% CI] |
|---|---:|---:|---:|---:|
| DGraphFin | 0.05342 | **0.0544 ± 0.0012** | 0.8278 ± 0.0011 | 0.947 [0.554, 1.340] |
| Elliptic | 0.78426 | **0.7873 ± 0.0018** | 0.9329 ± 0.0018 | 3.012 [1.224, 4.800] |
| T-Finance | 0.91118 | **0.9175 ± 0.0014** | 0.9792 ± 0.0006 | 6.289 [4.003, 8.575] |

> **Important for interpreting Table 6.** The archived implementation retained action indices when a ledger missed the margin. This affected attribution to the core branch. The historical 90.0% gain-retention figure cannot be attributed to margin-qualified cores. The `archive` profile preserves the historical behavior. The `paper` profile implements the Algorithm 1 fallback in both validation and testing. [See the discrepancy, a minimal test and the fixed-controller sensitivity analysis](docs/routing.md).

## Fit from prepared inputs

The benchmark pipeline starts with a prepared graph and frozen anchor exports. See the [input contract](docs/data.md) before running these commands. Pick a routing profile explicitly. The two profiles write to separate directories.

```bash
python run.py --dataset dgraphfin --seed 42 --routing archive
python run.py --dataset dgraphfin --seed 42 --routing paper
```

Each run produces an ordered ledger, core records, a fitted transfer controller, test scores and an `evaluation.json` summary. A fresh fit may choose different actions. The submitted numbers above are verified against the archived outputs.

## Repository guide

| Path | Contents |
|---|---|
| [evicore/](evicore/) | Graph inputs, prior, response encoder, connected search and deletion replay |
| [evicore/transfer/](evicore/transfer/) | Boundary contribution targets, transfer regressors and ranking update |
| [configs/](configs/) | Seed-specific configurations and archived controller selections for all three datasets |
| [scripts/](scripts/) | Numerical verification, synthetic training, table export and optional checkpoint replay |
| [results/](results/) | Metric totals, per-seed diagnostics and local model replay reports |
| [tests/](tests/) | Algorithm invariants and regression tests |
| [docs/](docs/) | Training protocol, evidence definitions and implementation differences |

**Scope and availability.** This review copy contains the EviCore implementation and numerical checks. It excludes original graphs, identifiers, per-node predictions, fitted checkpoints, raw-to-anchor pipelines and the 20 baseline implementations. The original fitted selectors are unavailable. The [evaluation guide](docs/experiments.md) distinguishes checks runnable here from those that require the authors' archived inputs. Dataset access and redistribution remain subject to the original providers' terms.

**Citation and reuse.** The manuscript is under anonymous review. Publication metadata and a public software license have not been assigned.
