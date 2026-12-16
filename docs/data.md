# Data, training and evaluation

[Overview](../README.md) · [Experiment map](experiments.md) · [Routing](routing.md)

## What is needed

The numerical verifier and the CPU demonstration run without the benchmarks. Training a benchmark requires its prepared graph, fixed split and aligned anchor features and scores. These data are separate from the repository. Use authorized local exports from the same pipeline when comparing with the submitted numbers. A different upstream ranking defines a new experiment.

| Dataset | Unit | Train / validation / test labeled rows | Test positives | Queries per test pool | Top 1% |
|---|---|---:|---:|---:|---:|
| DGraphFin | Account | 857,899 / 183,862 / 183,840 | 2,326 | 10,000 | 1,839 |
| Elliptic | Transaction | 26,905 / 2,989 / 16,670 | 1,083 | 3,000 | 167 |
| T-Finance | Account | 15,742 / 7,792 / 15,823 | 725 | 3,000 | 159 |

- **DGraphFin** uses the official static-transductive split. Its 3,700,550 graph rows include background nodes. The archived input has 51 features and 4,300,999 directed edges. The anchor has a separate 191-column matrix on 1,225,601 rows. Two LightGBM models, gradient boosting, random forests and extra trees supply the ensemble described in Appendix B. Validation AUC selects mixture weights from 2,500 candidates. Unlabeled test covariates enter controller adaptation.
- **Elliptic** uses steps 1–30 for training, 31–34 for validation and 35–49 for testing. The prepared graph has 203,769 rows with 165 features and 234,355 edges. Fit feature scaling on the training period. The controller uses the inductive setting. The held-out period is ranked as a batch.
- **T-Finance** uses a fixed stratified split with seed 2 and 721 / 357 / 725 positives. Standardize the ten features on training nodes. Its full symmetric graph is static-transductive. One third of validation selected the upstream configuration by AP in the archived study. This release starts from the selected settings and fits transfer on full validation. The inductive controller flag disables test-covariate adaptation.

## Directory layout

The names below are resolved relative to `--inputs`. Use one anchor directory per seed, 42 through 46. Only seed 42 is illustrated.

```text
inputs/
├── dgraphfin/
│   ├── graph.npz
│   └── 42/
│       ├── anchor_features.npz
│       └── anchor_scores.npz
├── elliptic/
│   ├── graph.npz
│   └── 42/
│       ├── anchor_features.npz
│       └── anchor_scores.npz
└── tfinance/
    ├── prepared/
    │   ├── nodes.npz
    │   ├── edge_index.npy
    │   ├── neighbors.npy
    │   └── indptr.npy
    └── 42/
        ├── anchor_features.npz
        └── anchor_scores.npz
```

| Input | Expected arrays |
|---|---|
| Graph or nodes | `x[N,F]`, `y[N]`, disjoint boolean `train_mask`, `valid_mask`, `test_mask`. Evaluated labels are 0 or 1. Keep background rows outside the masks. |
| DGraphFin or Elliptic graph | `edge_index[2,E]` with zero-based node indices. Preserve row order and edge order. Include original `edge_type`, `edge_timestamp` or `time_step` fields where supplied. |
| T-Finance adjacency | The three NPY files share the original CSR order. `indptr` has N+1 entries and its last value equals the length of `neighbors`. The adapter uses each adjacency entry once. |
| Anchor features | Strictly increasing `node_ids[M]` in graph index space and `features[M,191]` on DGraphFin or `x[M,F]` on Elliptic and T-Finance. Include `time_step[M]` for Elliptic. |
| Anchor scores | The same `node_ids` in the same order, and `stage3_probability[M]` in [0,1]. Cover all validation and test IDs. |

Only use trusted graph exports and serialized model files. The historical graph and model readers support Python object deserialization. Check the digest against a trusted record before loading checkpoints.

## Running a fit

```bash
python run.py --dataset dgraphfin --seed 42 --routing archive
python run.py --dataset elliptic --seed 42 --routing paper
python run.py --dataset tfinance --seed 42 --routing paper
```

Use `--inputs` for an alternate input root and `--output` for an alternate output root. Each invocation runs one dataset and seed. The runner refuses to overwrite an existing run. For T-Finance it selects the symmetric adapter automatically. To inspect the prepared adjacency separately, run `python -m evicore.tfinance inputs/tfinance/prepared/nodes.npz`.

Output under `outputs/ROUTING/DATASET/seedSEED/` includes the following.

| Output | Use |
|---|---|
| `upstream/experiment_results.json` | Resolved settings, policy comparisons, validation exports and core statistics |
| `upstream/trajectories_*.jsonl`, `upstream/*minimal_cores.jsonl` | Ordered actions and core indices, separated by split |
| `upstream/prior_outputs.npz`, `upstream/evidence_model.pt` | Per-node prior outputs and response weights |
| `upstream/prior.joblib`, `upstream/selector.joblib` | Fitted objects saved for new runs. The selector omits the graph builder and per-node prior array. Reattach both before using it on the corresponding graph. |
| `ta_bcct/bcct_models.joblib`, `ta_bcct/bcct_results.json` | Six fitted regressors and controller selection details |
| `ta_bcct/bcct_test_scores.npz`, `evaluation.json` | Node-level outputs and final AP, AUC and Top-1% precision. Printed labels must be genuine binary labels. |

The original fitted selectors are unavailable. The additional checkpoints saved on new fits do not recover those objects. Treat every output directory as private. It may contain labels, paths, graph identifiers and model state.

## Optional archived-run checks

The optional commands below use symbolic paths. Replace `RUN` with an archived directory containing `upstream/` and `anchor/` (both anchor NPZ files). Use `CONTROLLER` for the matching directory containing `bcct_models.joblib` and `bcct_test_scores.npz`. The historical Elliptic controller was stored separately. Use the digest of the matching response network from [checkpoint_hashes.csv](../results/checkpoint_hashes.csv) for `EXPECTED_SHA256`.

```bash
python -m scripts.check_actions dgraphfin 42 inputs/dgraphfin/graph.npz RUN EXPECTED_SHA256
python -m scripts.check_archive dgraphfin 42 CONTROLLER/bcct_test_scores.npz --run RUN --controller CONTROLLER
python -m scripts.check_archive elliptic 42 CONTROLLER/bcct_test_scores.npz --run RUN --controller CONTROLLER
python -m scripts.check_archive tfinance 42 RUN/final_scores.npz --run RUN --controller CONTROLLER
```

Omit both optional paths for score-only evaluation. Original T-Finance controller exports have placeholder test labels, so that archive requires its unmasked `final_scores.npz`. The controller replay reads the archived per-seed selection from [configs](../configs/). For a fresh fit, use the newly saved `evaluation.json` and controller settings.

## Environment

Python 3.11.13, NumPy 2.4.6, pandas 3.0.6, SciPy 1.17.1, scikit-learn 1.9.1, PyTorch 2.8.0+cu128, LightGBM 4.6.0 and joblib 1.5.2 were used for the local checks. See [requirements.txt](../requirements.txt). The historical Elliptic anchor objects carry scikit-learn 1.2.2 metadata. Their exported scores were checked. Reloading those original objects in their historical environment remains unverified.

The synthetic example runs on CPU with 320 training, 160 validation and 160 test nodes. It fixes the synthetic anchor, limits the response model to two epochs, disables dropout and disables test-covariate adaptation. Small validation strata can trigger a five-fold warning. The benchmark retains dropout 0.15. The original training hardware and exact floating-point execution are not prerequisites for metric verification.
