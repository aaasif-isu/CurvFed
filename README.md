# CurvFed: Personalized Federated Learning under Heterogeneous Client Distributions

Clean, modular research codebase for Personalized Federated Learning (PFL) under client data heterogeneity, centered on **Graph-Calibrated Decoupled Collaboration (`gcdc_js_prior_corrected`)** and paper-faithful comparisons across **18 published baselines** spanning standard/split-head FL (`local_only`, `fedavg`, `fedavg_ft`, `fedprox_ft`, `fedrep`, `fedrod`), continuous collaboration graphs & hypernetworks (`fedamp`, `pfedgraph`, `graphrx`, `fedaghn`, `pfedccg_js`, `pfedccg_cos`), clustered & coalition FL (`cfl`, `fedcollab`, `cflgp`, `fedgwc`), and classifier collaboration (`fedpac`, `pfedcs`).

## Directory Structure

```text
CurvFed/
├── run.py                          # Single CLI entry point
├── config.yaml                     # Unified configuration (scalars or sweep lists)
├── requirements.txt                # Python dependencies
├── src/
│   ├── data/
│   │   ├── datasets.py             # CIFAR-10 (official pFedCCG transforms), CIFAR-100, MNIST, Fashion-MNIST
│   │   └── partition.py            # Capped Dirichlet (official pFedCCG), standard Dirichlet, IID, TV distance
│   ├── models/
│   │   ├── resnet_cifar_gn.py      # Official ResNet-10 + GroupNorm (`resnet10_gn`)
│   │   ├── resnet.py               # ResNet-18 (`resnet18`)
│   │   └── smallcnn.py             # Compact CNN (`smallcnn`)
│   ├── methods/
│   │   ├── common.py               # Shared aggregation, Balanced Softmax, Laplace log-prior, linear collapse
│   │   ├── baselines.py            # local_only, fedavg, fedavg_ft, fedprox_ft, fedrep
│   │   ├── collab_graphs.py        # fedamp (standard & heuristic), graphrx, fedaghn
│   │   ├── clustered.py            # cfl, fedcollab, fedgwc, cflgp
│   │   ├── classifier_collab.py    # fedpac, pfedcs
│   │   ├── pfedgraph.py            # pfedgraph (Ye et al., ICML 2023)
│   │   ├── pfedccg.py              # pfedccg_js, pfedccg_cos (Yin et al., ICML 2026)
│   │   ├── fedrod.py               # fedrod (Chen & Chao, ICLR 2022) & balanced_plus_local_prior control
│   │   └── gcdc.py                 # gcdc_js & gcdc_js_prior_corrected
│   └── training/
│       ├── config.py               # Strict validation, method-scoped sweep expansion, execution grouping
│       ├── evaluator.py            # PreAgg, PostAgg, OfficialBest, Global Acc, ErrAbs/ErrPre, cached-feature eval
│       ├── io.py                   # Seeding, collision-free paths, configurable checkpoints, output writers
│       └── runner.py               # Deterministic training loop, auto-resume, zero-duplicate GCDC execution
├── tests/
│   ├── test_methods.py             # Mathematical, solver, gradient-flow, collapse, and partition-parity unit tests
│   └── test_config_and_runner.py   # Sweep rules, validation, checkpoint/resume, and end-to-end CPU smoke tests
├── data/                           # Datasets
├── results/                        # Active benchmark results and new experiment outputs (`results/runs/`)
└── archive/                        # Archived exploratory methods, legacy scripts, configs, and historical results
```

## Quick Start

1. **Preview expanded experiments (dry-run validation, no training):**
   ```bash
   ./curvfed/bin/python run.py --dry-run
   ```

2. **Execute configured experiments sequentially:**
   ```bash
   ./curvfed/bin/python run.py
   ./curvfed/bin/python run.py --config config.yaml
   ```

3. **Run CPU unit and smoke tests:**
   ```bash
   ./curvfed/bin/pytest -q
   ```

## Configuration & Execution Design (`config.yaml`)

- **Single Values and Experiment Sweeps**: Any experiment parameter (`method`, `dataset`, `partition`, `beta`, `model`, `num_users`, `comm_rounds`, `local_epochs`, `lr`, `seed`, etc.) or method-specific parameter (`pfedccg.*`, `gcdc.*`, `pfedgraph.*`, `fedavg_ft.*`) accepts either a single scalar or a YAML list (e.g., `seed: [42, 43, 44]`).
- **Method-Scoped Sweeps**: Method-specific parameter sweeps expand *only* for methods that use that block (e.g., sweeping `gcdc.prior_tau` does not duplicate `fedrod` or `pfedccg_js` runs).
- **Ordinary Lists vs. Sweeps**: `execution.checkpoint_rounds` and `execution.save_matrix_rounds` are typed as ordinary lists of round numbers for a single run, never sweep dimensions. Runtime settings under `execution.*` are never swept.
- **Zero-Duplicate GCDC Evaluation**: When `gcdc_js`, `gcdc_js_prior_corrected` (across one or more `(prior_epsilon, prior_tau)` pairs), and `balanced_plus_local_prior` share a training configuration, `runner.py` executes **one** training pass and co-evaluates all variants from cached shared-backbone features, saving each into its own independent directory. If `gcdc_js` checkpoints already cover all evaluation rounds on disk, new `(prior_epsilon, prior_tau)` configurations evaluate post-hoc with zero retraining.
- **Configurable Disk I/O & Safe Outputs**:
  - `execution.checkpoint_every: 0` and `execution.checkpoint_rounds: []` avoid checkpoint disk writes by default; set `checkpoint_every: K` for rolling `latest.pt` crash recovery or `checkpoint_rounds: [25, 50]` for milestone checkpoints.
  - Completed runs with matching `resolved_config.yaml` are skipped when `skip_completed: true`. Existing directories are never overwritten.

## Documented Baseline Notes & Adaptations

- **FedAMP (`fedamp`; Huang et al., AAAI 2021)**: Supports both `variant: "standard"` (default, Eq. 5 Gaussian message passing) and `variant: "heuristic"` (`HeurFedAMP`, Eq. 8 cosine attention). Fixes the third-party `PFLlib` `p.data` bug so Eq. 6's proximal penalty $\frac{\lambda}{2\alpha_K}\|w - u_i^k\|_2^2$ has exact autograd gradients.
- **FedGWC (`fedgwc`; Licciardi et al., ICML 2025)**: Implements Paper Eqs. 1–4 and Algorithms 1–2 directly for arbitrary participation rates including full participation (`frac: 1.0`), avoiding three partial-sampling assumptions in `davedleo/FedGWC` (`alpha_new = |P_t|/|C| = 1.0`, `.T` column transposition on `P` in line 345, and `max_n_clusters = int(|C|/|P_t|) + 1 = 2`). Uses constant Robbins–Monro `interaction_alpha` in `(0, 1)` (Appendix F default `0.1`), Paper Eq. 4 row-wise Unbiased Perception Vectors, `max_clusters: 5`, and equal-length per-epoch loss traces across variable-size shards. Note that under `frac = 1.0`, Paper Eq. 3 yields rank-1 $P^t = \gamma^t \mathbf{1}^\top$, so Eq. 4 clusters clients by smoothed 1D Gaussian loss-conformity weights $\gamma_k^t$.
- **FedCollab (`fedcollab`; Bao et al., ICML 2023)**: Implements the official Stage-1 pairwise 2-client federated discriminator (`MLPDivergenceEstimator` / `LinearDivergenceEstimator` with configurable `disc_rounds`) and Stage-2 discrete coordinate-descent coalition solver, explicitly accounting for all Stage-1 discriminator communication (`cum_comm_mb`, `preproc_comm_mb`) and runtime (`preproc_time_sec`) in `summary.json`.
- **FedAGHN (`fedaghn`; Song et al., KBS 2025)**: Implements layer-wise attentive graph hypernetworks with exact chain-rule hypergradients in pure PyTorch (no `torch_geometric` dependency) and extends layer grouping to cover `GroupNorm` in addition to `Conv2d`, `Linear`, and `BatchNorm2d`.
- **FedPAC (`fedpac`; Xu et al., ICLR 2023)**: Replaces deprecated PyTorch 1.x `torch.eig` with `numpy.linalg.eigh` for symmetric PSD projection in the per-client classifier-collaboration QP.
