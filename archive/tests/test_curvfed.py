"""CPU unit tests for standard Federated Learning (FedAvg and TCA),
complete model training, dataset partitioning, and YAML configuration."""

import copy
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

torch.set_num_threads(1)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.default_config import ExperimentConfig
from src.core.client import Client
from src.core.server import Server
from src.core.train_utils import FedAvg, weighted_average
from src.data.partition import (
    build_generalized_test_indices,
    dataset_iid,
    partition_client_indices,
)
from src.methods.pfedccg import (
    build_S_from_1_minus_js,
    optimize_W_l2,
    pfedccg_aggregate_models,
    pfedccg_alpha_schedule,
)
from src.methods.tca import tca_aggregate_models
from src.models import build_model


def test_weighted_average_equals_fedavg_for_equal_weights():
    """1. Uniform sample-weighted aggregation matches FedAvg across floating-point and integer buffers."""
    torch.manual_seed(42)
    client_ids = [0, 1, 2, 3]
    state_list = [
        {
            "conv.weight": torch.randn(8, 4, 3, 3, dtype=torch.float32),
            "fc.bias": torch.randn(10, dtype=torch.float32),
            "bn.num_batches_tracked": torch.tensor(10 + cid, dtype=torch.int64),
        }
        for cid in client_ids
    ]
    equal_weights = [100, 100, 100, 100]

    expected_fedavg = FedAvg(state_list)
    weighted = weighted_average(state_list, equal_weights)

    for key in expected_fedavg:
        if torch.is_floating_point(expected_fedavg[key]):
            assert torch.allclose(weighted[key], expected_fedavg[key], atol=1e-6, rtol=1e-6)
        else:
            assert torch.equal(weighted[key], expected_fedavg[key])


def test_tca_aggregate_models_partial_participation_and_round_tracking():
    """2. tca_aggregate_models maps active_users rows/columns accurately, preserves inactive
    clients' personalized states, and tracks last_updated_round."""
    torch.manual_seed(42)
    cfg = ExperimentConfig(
        dataset="mnist",
        model="smallcnn",
        num_users=4,
        alpha=0.5,
        seed=42,
        global_rounds=1,
        local_epochs=1,
        learning_rate=0.01,
        frac=0.5,
        batch_size=8,
        smoke_test=True,
    )
    device = torch.device("cpu")
    base_model = build_model(cfg).to(device)
    server = Server(global_model=base_model, device=device, num_users=4)
    assert server.last_updated_round == {0: 0, 1: 0, 2: 0, 3: 0}

    init_pers_0 = copy.deepcopy(server.personalized_states[0])
    init_pers_2 = copy.deepcopy(server.personalized_states[2])

    # Only clients 1 and 3 are active in round 1
    w1 = {k: torch.zeros_like(v) for k, v in base_model.state_dict().items()}
    w3 = {
        k: (torch.ones_like(v) if torch.is_floating_point(v) else v.clone())
        for k, v in base_model.state_dict().items()
    }
    A = np.array([[0.8, 0.2], [0.1, 0.9]], dtype=np.float64)
    rho = np.array([0.25, 0.75], dtype=np.float64)

    w_glob, pers_by_id = tca_aggregate_models([w1, w3], A, rho, active_users=[1, 3])
    assert set(pers_by_id.keys()) == {1, 3}
    server.update_from_tca(w_glob, pers_by_id, round_num=1)

    # Active clients 1 and 3 updated at round 1; inactive clients 0 and 2 remain at round 0
    assert server.last_updated_round == {0: 0, 1: 1, 2: 0, 3: 1}
    for k in init_pers_0:
        assert torch.equal(server.personalized_states[0][k], init_pers_0[k])
        assert torch.equal(server.personalized_states[2][k], init_pers_2[k])

    dec_init_1 = server.get_client_init_state(1, method="tca", tca_mode="decoupled")
    fb_init_1 = server.get_client_init_state(1, method="tca", tca_mode="feedback")
    fb_init_3 = server.get_client_init_state(3, method="tca", tca_mode="feedback")

    for k in w_glob:
        if torch.is_floating_point(w_glob[k]):
            assert torch.allclose(dec_init_1[k], torch.full_like(w_glob[k], 0.75), atol=1e-6)
            assert torch.allclose(fb_init_1[k], torch.full_like(w_glob[k], 0.2), atol=1e-6)
            assert torch.allclose(fb_init_3[k], torch.full_like(w_glob[k], 0.9), atol=1e-6)


def test_local_only_initialization_and_partial_participation():
    """3. Local-Only initializes all clients from the same Round 0 model, retains each active
    client's model across rounds without cross-client mixing, and preserves inactive clients' models."""
    torch.manual_seed(42)
    cfg = ExperimentConfig(
        dataset="mnist",
        model="smallcnn",
        method="local_only",
        num_users=4,
        alpha=0.5,
        seed=42,
        global_rounds=2,
        local_epochs=1,
        learning_rate=0.01,
        frac=0.5,
        batch_size=8,
        smoke_test=True,
    )
    device = torch.device("cpu")
    base_model = build_model(cfg).to(device)
    server = Server(global_model=base_model, device=device, num_users=4)

    # At Round 0, all clients start from the identical initial model
    init_states = [server.get_client_init_state(cid, method="local_only") for cid in range(4)]
    for cid in range(4):
        for k in server.global_state:
            assert torch.equal(init_states[cid][k], server.global_state[k])

    # Round 1: only clients 0 and 2 are active
    w0_r1 = {
        k: (torch.full_like(v, 2.0) if torch.is_floating_point(v) else v.clone())
        for k, v in base_model.state_dict().items()
    }
    w2_r1 = {
        k: (torch.full_like(v, 5.0) if torch.is_floating_point(v) else v.clone())
        for k, v in base_model.state_dict().items()
    }
    server.update_from_local_only({0: w0_r1, 2: w2_r1}, round_num=1)

    assert server.last_updated_round == {0: 1, 1: 0, 2: 1, 3: 0}

    # Global state must remain untouched (no cross-client aggregation)
    for k in server.global_state:
        assert torch.equal(server.global_state[k], init_states[0][k])

    # Round 2 initialization: active clients 0 and 2 start from their own Round-1 models;
    # inactive clients 1 and 3 retain their untouched Round-0 models.
    r2_init_0 = server.get_client_init_state(0, method="local_only")
    r2_init_1 = server.get_client_init_state(1, method="local_only")
    r2_init_2 = server.get_client_init_state(2, method="local_only")
    r2_init_3 = server.get_client_init_state(3, method="local_only")

    for k in server.global_state:
        if torch.is_floating_point(server.global_state[k]):
            assert torch.allclose(r2_init_0[k], torch.full_like(r2_init_0[k], 2.0))
            assert torch.allclose(r2_init_2[k], torch.full_like(r2_init_2[k], 5.0))
        assert torch.equal(r2_init_1[k], init_states[1][k])
        assert torch.equal(r2_init_3[k], init_states[3][k])




def test_baseline_global_model_changes_after_one_round_when_frac_less_than_one():
    """3. The baseline global model changes after one round when FRAC < 1."""
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = ExperimentConfig(
        dataset="mnist",
        model="smallcnn",
        num_users=4,
        alpha=0.5,
        seed=42,
        global_rounds=1,
        local_epochs=1,
        learning_rate=0.01,
        frac=0.5,  # FRAC < 1: only 2 of 4 clients active
        batch_size=8,
        smoke_test=True,
    )

    assert cfg.num_active_clients == 2 < cfg.num_users

    device = torch.device("cpu")
    images = torch.randn(64, 1, 28, 28)
    labels = torch.randint(0, 10, (64,))
    synthetic_dataset = TensorDataset(images, labels)
    dict_users = dataset_iid(len(synthetic_dataset), num_users=cfg.num_users, seed=cfg.seed)

    base_model = build_model(cfg).to(device)
    server = Server(
        global_model=base_model,
        device=device,
        num_users=cfg.num_users,
    )

    initial_global_state = copy.deepcopy(server.global_state)

    active_users = [0, 1]  # 2 active clients out of 4 (FRAC = 0.5 < 1.0)
    w_locals = []
    sample_counts = []

    for idx in active_users:
        local = Client(
            idx=idx,
            lr=cfg.learning_rate,
            device=device,
            batch_size=cfg.batch_size,
            local_ep=cfg.local_epochs,
            dataset_train=synthetic_dataset,
            dataset_test=synthetic_dataset,
            idxs=dict_users[idx],
            idxs_test=dict_users[idx],
        )
        net = copy.deepcopy(server.global_model).to(device)
        net.load_state_dict(server.get_client_init_state(idx, method="baseline"))
        w_client = local.train(net)
        w_locals.append(w_client)
        sample_counts.append(len(dict_users[idx]))

    updated_global_state = server.aggregate_fedavg(w_locals, sample_counts)

    changed_keys = [
        k
        for k in initial_global_state
        if not torch.allclose(initial_global_state[k], updated_global_state[k])
    ]
    assert len(changed_keys) > 0, "Baseline global model did not change when FRAC < 1"



def test_iid_partition_is_disjoint_and_covers_dataset():
    """4. The IID partition is disjoint and covers the dataset."""
    num_samples = 1000
    num_users = 10
    labels = np.arange(num_samples) % 10

    cfg = ExperimentConfig(
        dataset="mnist",
        model="smallcnn",
        num_users=num_users,
        alpha=999999,
        seed=42,
        global_rounds=1,
        local_epochs=1,
        learning_rate=0.001,
        frac=1.0,
        batch_size=32,
        smoke_test=True,
    )
    assert cfg.iid_like

    dummy_dataset = list(range(num_samples))
    dict_users = partition_client_indices(cfg, dummy_dataset, labels)

    assert len(dict_users) == num_users
    for i in range(num_users):
        for j in range(i + 1, num_users):
            overlap = set(dict_users[i]).intersection(set(dict_users[j]))
            assert len(overlap) == 0, f"Clients {i} and {j} share {len(overlap)} indices"

    all_assigned = [idx for idxs in dict_users.values() for idx in idxs]
    assert len(all_assigned) == num_samples
    assert set(all_assigned) == set(range(num_samples))


def test_load_and_save_yaml_config(tmp_path):
    """5. YAML configuration file loads all parameters accurately and validates keys."""
    from configs.default_config import (
        DEFAULT_YAML_PATH,
        load_config_from_yaml,
        save_config_to_yaml,
    )

    # Default repo config.yaml must load cleanly
    assert DEFAULT_YAML_PATH.exists()
    default_cfg = load_config_from_yaml(DEFAULT_YAML_PATH)
    assert default_cfg.method in ("baseline", "fedavg", "local_only", "tca")


    # Custom YAML with specific parameters
    custom_yaml = tmp_path / "custom_exp.yaml"
    custom_yaml.write_text(
        """
method: "tca"
dataset: "mnist"
model: "smallcnn"
num_users: 10
frac: 0.5
alpha: 0.1
seed: 123
global_rounds: 3
local_epochs: 2
learning_rate: 0.005
batch_size: 32
save_excel: false
output_dir: "results/test_yaml_run"
tca:
  mode: "feedback"
  cost: "update"
  marginal: "unbalanced"
  tau: 2.0
  var_scale: 0.5
  calibrate: true
""",
        encoding="utf-8",
    )
    cfg = load_config_from_yaml(custom_yaml)
    assert cfg.method == "tca"
    assert cfg.dataset == "mnist"
    assert cfg.model == "smallcnn"
    assert cfg.num_users == 10
    assert cfg.frac == 0.5
    assert cfg.num_active_clients == 5
    assert cfg.alpha == 0.1
    assert cfg.seed == 123
    assert cfg.global_rounds == 3
    assert cfg.local_epochs == 2
    assert cfg.learning_rate == 0.005
    assert cfg.batch_size == 32
    assert cfg.save_excel is False
    assert cfg.output_dir == "results/test_yaml_run"
    assert cfg.tca_mode == "feedback"
    assert cfg.tca_cost == "update"
    assert cfg.tca_marginal == "unbalanced"
    assert cfg.tca_tau == 2.0
    assert cfg.tca_var_scale == 0.5
    assert cfg.tca_calibrate is True


    # Round-trip save and reload
    saved_yaml = tmp_path / "saved.yaml"
    save_config_to_yaml(cfg, saved_yaml)
    reloaded = load_config_from_yaml(saved_yaml)
    assert reloaded == cfg

    # Unknown key raises helpful ValueError
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("non_existent_param: 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown parameter"):
        load_config_from_yaml(bad_yaml)


def test_build_generalized_test_indices_balanced_deterministic_and_rng_safe():
    """6. build_generalized_test_indices constructs a class-balanced subset respecting
    max_test_samples, is deterministic across methods/partitions, and preserves global RNG state."""
    import random

    test_labels = np.repeat(np.arange(10, dtype=np.int64), 1000)
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state()

    idxs_a = build_generalized_test_indices(
        test_labels, num_classes=10, seed=42, max_test_samples=1024
    )
    idxs_b = build_generalized_test_indices(
        test_labels, num_classes=10, seed=42, max_test_samples=1024
    )

    assert idxs_a == idxs_b
    assert len(idxs_a) == 1024
    assert len(set(idxs_a)) == 1024
    cls_counts = np.bincount(test_labels[idxs_a], minlength=10)
    # 1024 across 10 classes -> four classes have 103 and six classes have 102
    assert sorted(cls_counts.tolist()) == [102] * 6 + [103] * 4

    # Global RNG states must remain untouched
    assert random.getstate() == py_before
    assert np.array_equal(np.random.get_state()[1], np_before[1])
    assert torch.equal(torch.get_rng_state(), torch_before)


def test_pfedccg_optimize_W_l2_constraints_and_similarity():
    """7. pFedCCG optimize_W_l2 satisfies non-negativity, row-stochasticity, detailed balance
    q_i W_ij = q_j W_ji, stationary distribution q^T W = q^T, and rewards label similarity."""
    q = np.array([100.0, 200.0, 150.0, 250.0], dtype=np.float64)
    q = q / q.sum()
    d = np.array(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.85, 0.15, 0.0, 0.0],
            [0.0, 0.0, 0.9, 0.1],
            [0.0, 0.0, 0.85, 0.15],
        ],
        dtype=np.float64,
    )

    S = build_S_from_1_minus_js(d)
    assert S.shape == (4, 4)
    assert np.allclose(S, S.T, atol=1e-12)
    assert np.allclose(np.diag(S), 1.0, atol=1e-12)
    assert np.all((S >= 0.0) & (S <= 1.0))
    # Clients (0,1) and (2,3) have similar label distributions; cross-cluster pairs are disjoint
    assert S[0, 1] > 0.9
    assert S[0, 2] == pytest.approx(0.0, abs=1e-9)

    alpha_0 = pfedccg_alpha_schedule(0)
    alpha_25 = pfedccg_alpha_schedule(25)
    alpha_50 = pfedccg_alpha_schedule(50)
    assert 0.2 < alpha_0 < alpha_25 < alpha_50 < 0.4
    assert alpha_25 == pytest.approx(0.3, abs=1e-12)

    W = optimize_W_l2(q, d, alpha=alpha_25)
    assert W.shape == (4, 4)
    assert np.all(W >= -1e-9)
    # Row-stochasticity: sum_j W_ij = 1
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-6)
    # Detailed balance: K_ij = q_i W_ij is symmetric
    K = q[:, None] * W
    assert np.allclose(K, K.T, atol=1e-5)
    # Stationary distribution: q^T W = q^T
    assert np.allclose(q @ W, q, atol=1e-5)
    # Collaboration weight with similar client exceeds disjoint client
    assert W[0, 1] > W[0, 2]
    assert W[2, 3] > W[2, 0]


def test_pfedccg_aggregate_models_and_server_update():
    """8. pFedCCG model aggregation and Server.update_from_pfedccg update active clients'
    personalized models while preserving inactive clients when frac < 1."""
    torch.manual_seed(42)
    cfg = ExperimentConfig(
        dataset="mnist",
        model="smallcnn",
        num_users=4,
        alpha=0.1,
        seed=42,
        global_rounds=1,
        local_epochs=1,
        learning_rate=0.01,
        frac=0.5,
        batch_size=8,
        method="pfedccg",
        smoke_test=True,
    )
    device = torch.device("cpu")
    base_model = build_model(cfg).to(device)
    server = Server(global_model=base_model, device=device, num_users=4)
    init_pers_1 = copy.deepcopy(server.personalized_states[1])

    w0 = {k: torch.zeros_like(v) for k, v in base_model.state_dict().items()}
    w2 = {
        k: (torch.ones_like(v) if torch.is_floating_point(v) else v.clone())
        for k, v in base_model.state_dict().items()
    }
    q_active = np.array([0.4, 0.6], dtype=np.float64)
    d_active = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float64)
    W = optimize_W_l2(q_active, d_active, alpha=0.3)

    w_glob, pers_by_id = pfedccg_aggregate_models(
        [w0, w2], W, q_active, active_users=[0, 2]
    )
    server.update_from_pfedccg(w_glob, pers_by_id, round_num=1)

    assert server.last_updated_round == {0: 1, 1: 0, 2: 1, 3: 0}
    for k in init_pers_1:
        assert torch.equal(server.personalized_states[1][k], init_pers_1[k])

    init_next_0 = server.get_client_init_state(0, method="pfedccg")
    for k in init_next_0:
        assert torch.equal(init_next_0[k], server.personalized_states[0][k])






