# CurvFed: Federated Learning with Transport-Curvature Aggregation (TCA)

This repository implements standard **centralized-server Federated Learning (FL)** comparing **FedAvg (baseline)**, **Local-Only (`local_only`)**, **pFedCCG (`pfedccg`, ICML 2026)**, and personalized **Transport-Curvature Aggregation (TCA)** under IID and Dirichlet non-IID client data distributions.

## Architecture Overview

- **Clients (`src/core/client.py`)**: Each active client trains a complete neural network (`ResNet18`, `SmallCNN`, or `CharLSTM`) locally using standard forward and backward propagation on its private dataset shard.
- **Central Server (`src/core/server.py`)**: Coordinates client initialization and aggregates complete client model updates without participating in forward/backward propagation.
  - In **FedAvg (`fedavg` / `baseline`)** and **TCA `decoupled` mode**, active clients start each round from the current global model $\theta_{\text{glob}}^{(t)}$.
  - In **Local-Only (`local_only`)**, **pFedCCG (`pfedccg`)**, and **TCA `feedback` mode**, each active client starts its next local training round from its own personalized/local model $\theta_i^{(t)}$.

## Supported Aggregation Methods

1. **FedAvg (`fedavg` / `baseline`)** — Standard sample-weighted Federated Averaging across active client models ($\theta_{\text{glob}} = \sum_k \rho_k \theta_k$).
2. **Local-Only (`local_only`)** — Purely local personalized baseline ($A = I$): all clients start from the same initial model at Round 0, train on their own private datasets, and retain their own local models across rounds without any cross-client parameter averaging or exchange. Because no global model is aggregated, global test accuracy/loss is reported as `N/A` (`NaN`), while per-client personalized and generalized accuracies are evaluated on each client's held-out test partition and the shared balanced test subset.
3. **pFedCCG (`pfedccg`)** — Controlled Collaboration Geometry for Personalized Federated Learning (ICML 2026; [YinHonb/pFedCCG](https://github.com/YinHonb/pFedCCG)):
   - **Data-Distribution Similarity ($S$)**: Pairwise Jensen–Shannon similarity $S_{ij} = \text{clip}(1 - \text{JS}_{\log_2}(d_i \,\|\, d_j), 0, 1)$ computed from client training label distributions $d_i$.
   - **L2 Collaboration Optimization (`optimize_W_l2`)**: Projected gradient descent over symmetric conductances $K_{ij} = q_i W_{ij}$ subject to non-negativity $K_{ij} \ge 0$ (`C1`) and detailed-balance / row-sum constraints $K = K^\top, K \mathbf{1} = q$ (`C2`), recovering the row-stochastic collaboration matrix $W_{ij} = K_{ij} / q_i$.
   - **Collaboration-Strength Schedule (`pfedccg_alpha_schedule`)**: Sigmoid schedule $\alpha(t) = 0.2 + \frac{0.2}{1 + \exp((25 - t)/7)}$ at 0-indexed round $t$.
4. **Transport-Curvature Aggregation (`tca`)** — Optimal-transport-based personalized and global model aggregation with Ollivier–Ricci plan curvature diagnostics and lazy feedback calibration:
   - **Modes (`tca.mode`)**: `decoupled` (clients initialize from global model) or `feedback` (clients initialize from their personalized models)
   - **Cost matrix (`tca.cost`)**: `update` (median-normalized pairwise Euclidean distance between client model update vectors $\Delta \theta_k$)
   - **Marginal constraints (`tca.marginal`)**: `hard` (column marginal matched to sample weights $\rho$), `unbalanced` (KL divergence penalty with weight `tca.tau`), or `none` (unconstrained row-wise quadratic program)
   - **Variance regularization (`tca.var_scale`)**: Per-client variance weight $v_k = \text{var\_scale} \cdot \bar{n} / n_k$
   - **Curvature calibration (`tca.calibrate`, `tca.kappa_target`)**: Lazy mixing $(1 - \beta) I + \beta A$ using the estimated half-round contraction rate $q$


## Supported Datasets and Models

| Dataset | Model | Configuration |
|---|---|---|
| CIFAR-10 | ResNet18 / SmallCNN | `dataset: "cifar10"`, `model: "resnet18"` or `"smallcnn"` |
| MNIST | ResNet18 / SmallCNN | `dataset: "mnist"`, `model: "resnet18"` or `"smallcnn"` |
| Shakespeare | CharLSTM | `dataset: "shakespeare"`, `model: "charlstm"` |

## Repository Structure

```text
CurvFed/
├── run.py                            # Unified experiment entry point
├── config.yaml                       # Central YAML configuration and named presets
├── config.py                         # Python config re-exports
├── configs/
│   ├── default_config.py             # ExperimentConfig dataclass & YAML loader
│   └── smoke_test_config.py          # Fast CPU smoke-test configuration
├── src/
│   ├── core/                         # Standard FL Client, Server, and averaging utilities
│   ├── data/                         # Dataset loaders and IID / Dirichlet partitioning
│   ├── methods/
│   │   └── tca.py                    # Transport-Curvature Aggregation (TCA)
│   └── models/                       # Complete ResNet18, SmallCNN, and CharLSTM models
├── scripts/
│   ├── run_experiment.py             # Main FL training, evaluation, and CLI runner
│   ├── run_phase2.sh                 # Multi-seed FedAvg + TCA experiment suite
│   ├── run_phase2.slurm              # Slurm batch script for Phase 2 suite
│   ├── summarize.py                  # Summarize results/*/round_metrics.csv
│   ├── summarize_phase2.py           # Summarize multi-seed Phase 2 runs
│   └── validate_tca_synthetic.py     # Standalone synthetic TCA validation check
├── tests/
│   ├── test_curvfed.py               # Unit tests for FL Client, Server, FedAvg, and config
│   └── test_tca.py                   # Unit tests for TCA plans, curvature, and calibration
├── results/                          # Experiment outputs (CSV, YAML, NPY, Excel)
└── archive/                          # Archived research scripts and historical code
```


## 1. Environment Setup

Python 3.9+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy pandas scipy scikit-learn pillow POT cvxpy pyyaml matplotlib openpyxl pytest
```


## 2. Configure and Run Experiments

All experiments are driven through `config.yaml` and the unified entry point `run.py` (or `scripts/run_experiment.py`).

### Using `config.yaml` presets

Select a named preset under `experiment:` in `config.yaml` (or set `experiment: "none"` to use the top-level keys directly):

- `fedavg`: Standard sample-weighted FedAvg baseline
- `local_only`: Local-Only personalized baseline (no parameter sharing after Round 0 initialization)
- `pfedccg`: pFedCCG (Controlled Collaboration Geometry) personalized baseline
- `tca_decoupled`: Decoupled TCA with update cost and hard marginal constraint

- `tca_local`: Decoupled TCA with no marginal constraint and small `var_scale` ($10^{-6}$)
- `tca_vs0.01`, `tca_vs0.1`, `tca_vs10`: Decoupled TCA across variance scales
- `tca_feedback_uncal`: Feedback TCA without lazy curvature calibration
- `tca_feedback_cal`: Feedback TCA with lazy curvature calibration (`calibrate: true`)
- `debug`, `fedavg_debug`, `pfedccg_debug`: Fast 2-round CPU smoke-test presets on MNIST + SmallCNN

Run with the active `config.yaml`:

```bash
python run.py
```

Or specify a custom YAML configuration file:

```bash
python run.py --config path/to/custom_config.yaml
```

### Command-Line Overrides

Any configuration parameter can also be overridden from the command line:

```bash
# Run FedAvg baseline
python scripts/run_experiment.py --method fedavg --dataset cifar10 --model resnet18 --alpha 0.1 --rounds 50

# Run Local-Only personalized baseline
python scripts/run_experiment.py --method local_only --dataset cifar10 --model resnet18 --alpha 0.1 --rounds 50

# Run Decoupled TCA (update cost, hard marginal)
python scripts/run_experiment.py --method tca --tca-mode decoupled --tca-cost update --tca-marginal hard --tca-var-scale 1.0


# Run Feedback TCA with lazy curvature calibration
python scripts/run_experiment.py --method tca --tca-mode feedback --tca-cost update --tca-marginal hard --tca-calibrate 1 --tca-kappa-target auto

# Fast CPU smoke test
python scripts/run_experiment.py --smoke-test
```

### Multi-Seed Suite and Summaries

To run the full multi-seed FedAvg and TCA comparison suite across Dirichlet $\alpha \in \{0.1, 0.5\}$:

```bash
bash scripts/run_phase2.sh
```

To summarize completed runs:

```bash
python scripts/summarize.py --results-root results
python scripts/summarize_phase2.py --results-root results/phase2
```

## 3. Evaluation Semantics, Partial Participation, and Mathematical Notes

### Global, Personalized, and Generalized Evaluation

At Round 0 and after every training round, CurvFed evaluates three distinct types of metrics in inference mode (`model.eval()`, `torch.no_grad()`):

1. **Global Test Accuracy (`global_acc_test`, `global_loss_test`, `global_generalized_acc`, `global_generalized_loss`)**:
   Evaluates the central server's global model $\theta_{\text{glob}}^{(t)} = \sum_{k \in S_t} \rho_k \theta_k^{(t)}$ on the pooled global test dataset (`eval_test_dataset`) and on the shared class-balanced generalized test set (`gen_test_dataset`). For **Local-Only (`local_only`)**, no global model is aggregated, so global test metrics are recorded as `NaN` (`N/A`).
2. **Per-Client Personalized Test Accuracy (`personalized_mean_acc`, `personalized_min_acc`, `personalized_std_acc`, `personalized_mean_loss`, `per_client_pers_acc`, `per_client_pers_loss`)**:
   Evaluates **all** $N = \text{num\_users}$ clients $i \in \{0, \dots, N-1\}$ on their respective fixed, held-out client test splits (`pers_test_datasets[i]`), where each client's test split mirrors its training class proportions:
   - In **FedAvg (`baseline`)**, every client is evaluated using the global model $\theta_{\text{glob}}^{(t)}$.
   - In **Local-Only (`local_only`)** and **TCA (`tca`)**, each client $i$ is evaluated using its own latest local/personalized model `server.personalized_states[i]`.
   - `personalized_mean_acc` is the unweighted **macro-average** $\frac{1}{N} \sum_{i=0}^{N-1} \text{Acc}_i$ across all $N$ clients, and `personalized_min_acc` is the worst-client accuracy $\min_{i \in \{0, \dots, N-1\}} \text{Acc}_i$. Evaluating all $N$ clients in all methods ensures that `personalized_mean_acc` and `personalized_min_acc` are directly comparable even when `frac < 1`.
3. **Per-Client Generalized Test Accuracy (`generalized_mean_acc`, `generalized_min_acc`, `generalized_std_acc`, `generalized_mean_loss`, `per_client_generalized_acc`, `per_client_generalized_loss`)**:
   Evaluates **all** $N = \text{num\_users}$ clients $i \in \{0, \dots, N-1\}$ (including inactive clients when `frac < 1`) on a single **shared, approximately class-balanced generalized test subset** (`gen_test_dataset`) constructed deterministically from `dataset_test` using `config.seed` and respecting `max_test_samples` (e.g., 1024 samples -> 102–103 samples per class across 10 classes), completely independent of client training partitions.
   - In **FedAvg (`baseline`)**, each client deploys the shared global model, so all clients achieve identical generalized accuracy (`generalized_std_acc == 0.0`).
   - In **TCA (`decoupled` and `feedback`)** and **Local-Only (`local_only`)**, each client $i$ is evaluated using its latest personalized/local model `server.personalized_states[i]` on the shared balanced test subset, directly measuring cross-class generalization alongside local specialization.
   - The shared generalized test indices are saved to `generalized_test_indices.{json,csv,npy}` in the run results directory for verification.
4. **Current-Round Post-Aggregation vs. Best-So-Far Metrics**:
   - All primary accuracy columns (`personalized_mean_acc`, `personalized_min_acc`, `generalized_mean_acc`, `generalized_min_acc`, `per_client_pers_acc`, `per_client_generalized_acc`) record the **current-round post-aggregation** evaluation at the end of round $t$.
   - Running best-so-far metrics are recorded in separate columns (`best_personalized_mean_acc`, `best_personalized_min_acc`, `best_generalized_mean_acc`, `best_generalized_min_acc`, and pFedCCG-style client-wise running maxima `best_clientwise_personalized_mean_acc`, `best_clientwise_generalized_mean_acc`, `best_per_client_pers_acc`, `best_per_client_generalized_acc`) so best-observed test accuracy is never conflated with final-round post-aggregation accuracy.


### Partial Participation (`frac < 1`) and Inactive Clients

- When `frac < 1`, $m = \max(1, \lfloor \text{frac} \cdot N \rfloor)$ active clients $S_t$ are sampled in round $t$.
- TCA constructs an $m \times m$ mixing matrix $A^{(t)}$ whose row/column index $r \in \{0, \dots, m-1\}$ maps to active client ID `active_users[r]`.
- Active clients $i \in S_t$ receive updated personalized models $\theta_{\text{pers}, i}^{(t)} = \sum_{k=0}^{m-1} A_{r_i, k}^{(t)} \theta_{\text{active\_users}[k]}^{(t)}$.
- Inactive clients $j \notin S_t$ retain their personalized state from their most recent active round (`server.last_updated_round[j]`, or round 0 if never sampled). No staleness-correction heuristic is applied to inactive clients' personalized states.

### Known Mathematical Properties & Limitations

1. **Lazy Calibration and Non-Uniform Hard Marginals**:
   In `lazy_calibrate()`, the calibrated plan $A_{\text{round}} = (1 - \beta) I + \beta A$ always preserves row-stochasticity ($\sum_k (A_{\text{round}})_{ik} = 1$). If $A$ satisfies the hard column marginal constraint $\sum_{i=1}^m A_{ik} = m \rho_k$, the column sums of $A_{\text{round}}$ are $(1 - \beta) + \beta m \rho_k$. When client sample weights are uniform ($\rho_k = 1/m$) or $\beta = 1$, hard column marginals are preserved exactly; when client sample sizes are unequal ($\rho_k \ne 1/m$) and $\beta < 1$, mixing with the identity matrix $I$ shifts column sums toward $1$ by $(1 - \beta)(1 - m \rho_k)$.
2. **Numerical Postprocessing in `solve_tca_plan()`**:
   After CVXPY/Clarabel solves the TCA program, entries below $10^{-7}$ are zeroed for numerical sparsity and rows are renormalized to sum to $1$. This guarantees exact row-stochasticity and satisfies the hard column marginal up to $O(m \cdot 10^{-7})$.
3. **Partial Participation in TCA `decoupled` Mode**:
   When `frac < 1`, inactive clients are not part of the $m \times m$ active transport plan $A^{(t)}$ and retain their personalized models from `last_updated_round[j]`.

## 4. Outputs and Result Formats

Each experiment run writes its artifacts to `results/<run_name>/` (or `--output-dir`):

- `resolved_config.yaml`: Full resolved `ExperimentConfig` used for the run
- `round_metrics.csv`: Round-by-round global test accuracy/loss, personalized test accuracy (`personalized_mean_acc`, `personalized_min_acc`, and per-client `per_client_pers_acc` JSON), active client IDs (`active_clients`), per-client last update round (`client_last_updated_round`), TCA curvature statistics (`kappa_min`, `kappa_mean`, `sparsity`, `inequality_violations`, `metric_violations`), TCA distance/collaboration diagnostics (`spearman_update_tv_rho`, `spearman_update_tv_pval`, `spearman_weight_tv_rho`, `spearman_weight_tv_pval`, `spearman_weight_label_sim_rho`, `mean_offdiag_tv`, `weighted_offdiag_tv`, `high_weight_similar_labels`), contraction estimates (`q_half_raw`, `per_client_q`, `median_q`, `beta`), and round wall-clock time
- `tca_diagnostics.csv`: Summary table across TCA rounds of active client IDs, Spearman rank correlations (over unique off-diagonal active client pairs) between model-update distances and label TV distances and between collaboration weights and label similarity, unweighted vs. collaboration-weighted off-diagonal TV distances, and whether high-weight pairs correspond to similar label distributions
- `rounds/round_XXX.csv`, `rounds/A_round_XXX.{npy,csv}`, `rounds/D_raw_round_XXX.{npy,csv}`, `rounds/D_norm_round_XXX.{npy,csv}`, `rounds/TV_round_XXX.{npy,csv}`, and `rounds/diagnostics_round_XXX.json`: Per-round metrics, TCA mixing matrices $A^{(t)}$, raw and median-normalized pairwise Euclidean update distance matrices, active-client pairwise label TV matrices, and JSON diagnostic summaries
- `client_label_histograms.csv` and `pairwise_label_tv_matrix.{csv,npy}`: Client label distributions and full pairwise Total Variation distance matrix
- `metrics_<experiment_tag>.xlsx`: Excel workbook of round metrics (when `save_excel: true`)


## 5. Tests and Validation

Unit tests for standard FL training/aggregation, dataset partitioning, YAML configuration, and TCA components are located in `tests/`:

```bash
pytest tests/
```

A standalone synthetic check for 2-client TCA feedback contraction and lazy calibration is available in:

```bash
python scripts/validate_tca_synthetic.py
```

## 6. Historical Results and Archive

Historical experiment workbooks, plotting scripts (`10_Clients_Results/`, `100_Clients_Results/`, `IID_Results_100_clients/`, `Old_Results/`), and archived research implementations (`archive/`, `analysis_scripts/`) are retained in the repository for reference.



