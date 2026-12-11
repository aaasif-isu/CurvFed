"""Unit tests for mathematical primitives, model interfaces, collapse parity, and pFedCCG partition parity."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_raw_dataset, partition_capped_dirichlet
from src.methods import (
    balanced_softmax_loss,
    collapse_gcdc_models,
    compute_gcdc_prior_shifts,
    make_zero_residual_head,
    optimize_W_l2,
    pfedccg_alpha_schedule,
    prepare_balanced_softmax_buffers,
)
from src.models import build_model, validate_model_compatibility
from src.training.evaluator import (
    evaluate_all_clients,
    evaluate_heads_from_cached_features,
    extract_shared_backbone_features,
)
from src.training.io import set_seed


def test_balanced_softmax_numerical_stability_and_absent_zero_grad():
    dev = torch.device("cpu")
    counts = np.array([50, 0, 10, 0, 0], dtype=np.int64)
    active, log_c, lmap = prepare_balanced_softmax_buffers(counts, dev)

    logits = torch.tensor(
        [[50.0, -50.0, 49.0, 100.0, -100.0], [-40.0, 60.0, -39.0, 0.0, 10.0]],
        requires_grad=True,
    )
    targets = torch.tensor([0, 2], dtype=torch.long)
    loss = balanced_softmax_loss(logits, targets, active, log_c, lmap)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.all(torch.isfinite(logits.grad))
    for absent_cls in (1, 3, 4):
        assert float(logits.grad[:, absent_cls].abs().max().item()) == 0.0

    counts_u = np.array([20, 20, 20, 20], dtype=np.int64)
    au, lcu, lmu = prepare_balanced_softmax_buffers(counts_u, dev)
    logits_u = torch.randn(8, 4)
    y_u = torch.randint(0, 4, (8,))
    assert np.isclose(
        float(balanced_softmax_loss(logits_u, y_u, au, lcu, lmu).item()),
        float(F.cross_entropy(logits_u, y_u).item()),
        atol=1e-6,
    )


def test_stop_gradient_isolation_and_gcdc_prior_shift():
    net = build_model("smallcnn", num_classes=4, input_channels=3)
    res = make_zero_residual_head(net.classifier.in_features, 4)
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 2, 0, 2], dtype=torch.long)

    feat = net.base(x)
    z_bal = net.classifier(feat)
    F.cross_entropy(z_bal.detach() + res(feat.detach()), y).backward()
    for p in net.parameters():
        assert p.grad is None
    assert res.weight.grad is not None and float(res.weight.grad.abs().max()) > 0.0

    cls_counts = np.array([[40, 0, 10, 0], [0, 30, 0, 20]], dtype=np.int64)
    assert np.allclose(compute_gcdc_prior_shifts(cls_counts, np.eye(2), epsilon=0.1, tau=1.0), 0.0, atol=1e-12)

    W = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np.float64)
    shifts = compute_gcdc_prior_shifts(cls_counts, W, epsilon=0.1, tau=0.5)
    p_hat = (cls_counts + 0.1) / (cls_counts.sum(axis=1, keepdims=True) + 0.4)
    assert np.allclose(shifts, 0.5 * (np.log(p_hat) - np.log(W @ p_hat)), atol=1e-12)


def test_collapse_and_cached_feature_eval_exact_parity():
    dev = torch.device("cpu")
    net = build_model("resnet10_gn", num_classes=5, input_channels=3).eval()
    bal_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    feat_dim = net.classifier.in_features

    rng = np.random.default_rng(7)
    res_states = [{"weight": torch.randn(5, feat_dim) * 0.1, "bias": torch.randn(5) * 0.1} for _ in range(3)]
    cls_counts = np.array([[10, 0, 5, 0, 5], [0, 12, 8, 0, 0], [3, 3, 3, 3, 0]], dtype=np.int64)
    dists = cls_counts / cls_counts.sum(axis=1, keepdims=True)
    W = np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    shifts = compute_gcdc_prior_shifts(cls_counts, W, epsilon=0.1, tau=1.0)

    x_test = torch.randn(24, 3, 32, 32)
    y_test = torch.tensor(rng.integers(0, 5, size=24), dtype=torch.long)
    loader = DataLoader(TensorDataset(x_test, y_test), batch_size=8, shuffle=False)

    collapsed = collapse_gcdc_models(bal_state, res_states, prior_shifts=shifts)
    p1, g1, ea1, ep1 = evaluate_all_clients(net, collapsed, loader, dists, cls_counts, dev, num_classes=5)

    H, Y_np, _ = extract_shared_backbone_features(net, bal_state, loader, dev)
    p2, g2, ea2, ep2 = evaluate_heads_from_cached_features(
        H, Y_np, bal_state, dists, cls_counts, 5, res_states=res_states, bias_offsets=shifts
    )
    assert np.allclose(p1, p2, atol=1e-12)
    assert np.allclose(g1, g2, atol=1e-12)
    assert np.allclose(ea1, ea2, atol=1e-12)
    assert np.allclose(ep1, ep2, atol=1e-12)
    assert np.allclose(p1 + ea1 + ep1, 100.0, atol=1e-9)


def test_pfedccg_reversible_matrix_and_model_compatibility():
    rho = np.array([0.2, 0.3, 0.5])
    dists = np.array([[0.8, 0.2, 0.0], [0.7, 0.3, 0.0], [0.0, 0.1, 0.9]])
    W = optimize_W_l2(rho, dists, pfedccg_alpha_schedule(10))
    assert np.all(W >= -1e-12)
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-7)
    K = rho[:, None] * W
    assert np.allclose(K, K.T, atol=1e-6)

    with pytest.raises(ValueError, match="requires 3-channel"):
        validate_model_compatibility("resnet10_gn", input_channels=1)
    for m_name in ("resnet18", "smallcnn"):
        m = build_model(m_name, num_classes=10, input_channels=1)
        assert m(torch.randn(2, 1, 28, 28)).shape == (2, 10)


def test_cifar10_partition_parity_with_saved_faithful_results():
    saved_csv = "/work/hdd/bioh/aalasif/CurvFed/results/pfedccg_faithful_cifar10_n50_b0.2_r50_seed42/gcdc_js/client_sample_counts.csv"
    if not os.path.isfile(saved_csv):
        pytest.skip("Saved CIFAR-10 reference counts not present.")
    _, train_labels, _, _, _, _ = load_raw_dataset("cifar10", data_root="/work/hdd/bioh/aalasif/CurvFed/data", download=False)
    set_seed(42)
    net_map, _, _ = partition_capped_dirichlet(train_labels, n_parties=50, beta=0.2)
    totals = np.array([len(net_map[i]) for i in range(50)], dtype=np.int64)
    ref_df = pd.read_csv(saved_csv)
    assert np.array_equal(totals, ref_df["total_samples"].to_numpy())


def test_fedprox_and_fedamp_proximal_gradients_and_attention_variants():
    from src.methods import (
        fedamp_server_step,
        flatten_state_params,
        train_client_ce_epochs,
        train_client_fedamp_epochs,
        train_client_fedprox_epochs,
    )

    dev = torch.device("cpu")
    x = torch.zeros(8, 3, 32, 32)
    y = torch.zeros(8, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    set_seed(10)
    base_net = build_model("smallcnn", num_classes=4, input_channels=3)
    init_st = {k: v.detach().clone() for k, v in base_net.state_dict().items()}
    param_keys = [n for n, p in base_net.named_parameters() if p.requires_grad]
    shifted_anchor = {k: (v + 3.0 if k in param_keys else v.clone()) for k, v in init_st.items()}

    n_ce = build_model("smallcnn", num_classes=4, input_channels=3)
    n_ce.load_state_dict(init_st)
    st_ce, _ = train_client_ce_epochs(n_ce, loader, dev, epochs=1, lr=0.05, momentum=0.0, weight_decay=0.0)

    n_px = build_model("smallcnn", num_classes=4, input_channels=3)
    n_px.load_state_dict(init_st)
    st_px, _ = train_client_fedprox_epochs(
        n_px, shifted_anchor, loader, dev, epochs=1, mu=1.0, lr=0.05, momentum=0.0, weight_decay=0.0
    )

    n_amp = build_model("smallcnn", num_classes=4, input_channels=3)
    n_amp.load_state_dict(init_st)
    st_amp, _ = train_client_fedamp_epochs(
        n_amp, shifted_anchor, loader, dev, epochs=1, lam=0.5, alpha_k=0.5, lr=0.05, momentum=0.0, weight_decay=0.0
    )

    v_ce = flatten_state_params(st_ce, param_keys)
    v_px = flatten_state_params(st_px, param_keys)
    v_amp = flatten_state_params(st_amp, param_keys)
    v_anc = flatten_state_params(shifted_anchor, param_keys)
    assert np.linalg.norm(v_px - v_anc) < np.linalg.norm(v_ce - v_anc) - 1.0
    assert np.allclose(v_px, v_amp, atol=1e-6)

    st_near = {k: (v + 0.05 if k in param_keys else v.clone()) for k, v in init_st.items()}
    st_far = {k: (-2.0 * v + 1.5 if k in param_keys else v.clone()) for k, v in init_st.items()}
    for var in ("standard", "heuristic"):
        _, u_list, Xi = fedamp_server_step(
            [init_st, st_near, st_far], param_keys, [0.4, 0.3, 0.3],
            variant=var, alpha_k=0.1, sigma=1.0, self_weight=0.5,
        )
        assert len(u_list) == 3
        assert np.all(Xi >= -1e-12)
        assert np.allclose(Xi.sum(axis=1), 1.0, atol=1e-7)
        assert Xi[0, 1] > Xi[0, 2]

def test_graphrx_fedaghn_fedpac_and_pfedcs_mathematical_invariants():
    from src.methods import (
        compute_fedaghn_layer_weights,
        compute_graphrx_diff_matrix,
        extract_fedpac_stats_and_protos,
        fedaghn_server_step,
        get_classifier_keys,
        group_trainable_keys_by_layer,
        init_fedaghn_state,
        pfedcs_server_step,
        solve_fedpac_head_weights,
        solve_graphrx_matrix,
    )

    net0 = build_model("resnet10_gn", num_classes=4, input_channels=3)
    st0 = {k: v.detach().clone() for k, v in net0.state_dict().items()}
    pkeys = [n for n, p in net0.named_parameters() if p.requires_grad]
    st_a = {k: (v + 0.02 if k in pkeys else v.clone()) for k, v in st0.items()}
    st_b = {k: (v + 0.025 if k in pkeys else v.clone()) for k, v in st0.items()}
    st_c = {k: (v - 0.8 if k in pkeys else v.clone()) for k, v in st0.items()}
    diff_m = compute_graphrx_diff_matrix([st_a, st_b, st_c], st0, pkeys, dist_metric="l2")
    rho = [0.3, 0.3, 0.4]
    W_dir = solve_graphrx_matrix(diff_m, rho, hyper_c=0.1, directed_graph=True)
    W_sym = solve_graphrx_matrix(diff_m, rho, hyper_c=0.1, directed_graph=False)
    assert np.all(W_dir >= -1e-8) and np.allclose(W_dir.sum(axis=1), 1.0, atol=1e-5)
    assert W_dir[0, 1] > W_dir[0, 2]
    assert np.allclose(W_sym, W_sym.T, atol=1e-5) and np.allclose(W_sym.sum(axis=1), 1.0, atol=1e-5)

    groups = group_trainable_keys_by_layer(net0)
    covered = {k for _, ks in groups for k in ks}
    assert covered == set(pkeys)
    mod_map = dict(net0.named_modules())
    assert any(isinstance(mod_map[m], torch.nn.GroupNorm) for m, _ in groups if m in mod_map)

    ag_st = init_fedaghn_state(3, net0, st0, beta_init=0.5, gamma_init=0.1)
    _, pers1, W_ag1 = fedaghn_server_step(ag_st, [st0, st0, st0], [st_a, st_b, st_c], rho, hn_lr=0.05)
    assert np.allclose(W_ag1.sum(axis=1), 1.0, atol=1e-6)

    b0_ref = ag_st["betas"][0].clone().detach().requires_grad_(True)
    g0_ref = ag_st["gammas"][0].clone().detach().requires_grad_(True)
    w0_layers = compute_fedaghn_layer_weights(b0_ref, g0_ref, ag_st["prev_sim"][:, 0, :], 0, 0.0)
    next_locals = [
        {k: (pers1[i][k] - 0.03 * (i + 1) if k in pkeys else pers1[i][k].clone()) for k in pers1[i]}
        for i in range(3)
    ]
    full_loss = torch.tensor(0.0)
    for l_idx, (_, ks) in enumerate(groups):
        for k in ks:
            agg_k = sum(w0_layers[l_idx, j] * ag_st["prev_locals"][j][k].float() for j in range(3))
            delta_0k = pers1[0][k].float() - next_locals[0][k].float()
            full_loss = full_loss + torch.sum((-delta_0k) * agg_k)
    gb_ref, gg_ref = torch.autograd.grad(full_loss, (b0_ref, g0_ref))
    expected_b0 = b0_ref.detach() - 0.05 * gb_ref.detach()
    expected_g0 = torch.clamp(g0_ref.detach() - 0.05 * gg_ref.detach(), min=0.0)
    fedaghn_server_step(ag_st, pers1, next_locals, rho, hn_lr=0.05)
    assert torch.allclose(ag_st["betas"][0], expected_b0, rtol=1e-4, atol=1e-5)
    assert torch.allclose(ag_st["gammas"][0], expected_g0, rtol=1e-4, atol=1e-5)

    small = build_model("smallcnn", num_classes=4, input_channels=3)
    ldr_p = DataLoader(TensorDataset(torch.randn(12, 3, 32, 32), torch.tensor([0, 0, 1, 1] * 3)), batch_size=6)
    v_i, h_i, pr_i = extract_fedpac_stats_and_protos(small, ldr_p, np.array([6, 6, 0, 0]), torch.device("cpu"))
    assert v_i >= 0.0 and h_i.shape == (4, small.classifier.in_features) and set(pr_i.keys()) == {0, 1}
    W_pac = solve_fedpac_head_weights([0.05, 0.05, 0.5], [h_i, h_i + 1e-4, h_i + 5.0])
    assert np.allclose(W_pac.sum(axis=1), 1.0, atol=1e-6) and W_pac[0, 1] > W_pac[0, 2]

    hkeys = set(get_classifier_keys([n for n, p in small.named_parameters() if p.requires_grad]))
    s0 = {k: v.detach().clone() for k, v in small.state_dict().items()}
    s1 = {k: (v + 0.01 if k in hkeys else v.clone()) for k, v in s0.items()}
    s2 = {k: (v + 2.0 if k in hkeys else v.clone()) for k, v in s0.items()}
    s3 = {k: (v + 2.1 if k in hkeys else v.clone()) for k, v in s0.items()}
    _, _, teachers, W_cs = pfedcs_server_step(
        [s0, s1, s2, s3], np.array([50.0, 50.0, 50.0, 50.0]), [0.25] * 4, round_num=5, comm_rounds=10, head_keys=hkeys
    )
    assert len(teachers) == 4 and np.allclose(W_cs.sum(axis=1), 1.0, atol=1e-7)
    assert W_cs[0, 1] > W_cs[0, 2] and W_cs[0, 0] > 0.0

def test_cfl_fedcollab_fedgwc_full_participation_and_cflgp_clustering():
    from src.methods import (
        cfl_server_step,
        cflgp_server_step,
        fedgwc_server_step,
        get_classifier_keys,
        init_cfl_state,
        init_cflgp_state,
        init_fedgwc_state,
        prepare_fedcollab_coalitions,
    )

    net = build_model("smallcnn", num_classes=4, input_channels=3)
    st0 = {k: v.detach().clone() for k, v in net.state_dict().items()}
    pkeys = [n for n, p in net.named_parameters() if p.requires_grad]
    hkeys = sorted(get_classifier_keys(pkeys))

    # 1. CFL splits opposing client updates into {0, 1} and {2, 3}
    st_pos = {k: (v + 0.05 if k in pkeys else v.clone()) for k, v in st0.items()}
    st_neg = {k: (v - 0.05 if k in pkeys else v.clone()) for k, v in st0.items()}
    cfl_st = init_cfl_state(4)
    _, _, W_cfl = cfl_server_step(
        cfl_st, [st0] * 4, [st_pos, st_pos, st_neg, st_neg], pkeys, np.full(4, 0.25),
        round_num=5, eps_1=0.1, eps_2=0.01, split_warmup_rounds=0,
    )
    assert sorted(sorted(c) for c in cfl_st["clusters"]) == [[0, 1], [2, 3]]
    assert np.allclose(W_cfl[:2, 2:], 0.0) and np.allclose(W_cfl.sum(axis=1), 1.0)

    # 2. FedCollab pairwise discriminator + discrete coalition solver + preprocessing comm accounting
    dev = torch.device("cpu")
    ldrs = [
        DataLoader(TensorDataset(torch.ones(20, 3, 4, 4), torch.zeros(20, dtype=torch.long)), batch_size=10),
        DataLoader(TensorDataset(torch.ones(20, 3, 4, 4), torch.zeros(20, dtype=torch.long)), batch_size=10),
        DataLoader(TensorDataset(-torch.ones(20, 3, 4, 4), torch.full((20,), 3, dtype=torch.long)), batch_size=10),
        DataLoader(TensorDataset(-torch.ones(20, 3, 4, 4), torch.full((20,), 3, dtype=torch.long)), batch_size=10),
    ]
    W_fc, coals, disc_m, pre_info = prepare_fedcollab_coalitions(
        ldrs, np.full(4, 200.0), num_classes=4, device=dev, seed=42,
        c_gen=1.0, disc_type="C", disc_model="linear", disc_rounds=15, eval_rounds=5,
        early_stop=0, use_valid=False, solver_restarts=10,
    )
    assert disc_m[0, 2] > disc_m[0, 1] + 0.5
    assert sorted(sorted(c) for c in coals) == [[0, 1], [2, 3]]
    assert pre_info["preproc_disc_rounds_total"] == 6 * 15
    assert pre_info["preproc_comm_up_bytes"] == pre_info["preproc_comm_down_bytes"] > 0

    # 3. FedGWC under 100% full participation splits majority stochastic loss process {0,1,2,3} from outlier group {4,5}
    gwc_st = init_fedgwc_state(6)
    w_by_id = {i: st0 for i in range(6)}
    rng_gwc = np.random.default_rng(1234)
    for r in range(1, 45):
        traces = {
            i: (rng_gwc.normal(1.0, 0.03, size=4) if i < 4 else rng_gwc.normal(6.0, 0.03, size=4))
            for i in range(6)
        }
        _, _, W_gwc = fedgwc_server_step(
            gwc_st, w_by_id, traces, list(range(6)), np.full(6, 1.0 / 6.0),
            round_num=r, interaction_alpha=0.2, rbf_beta=4.0, epsilon=5e-3, max_clusters=4, min_cluster_size=2,
        )
    assert len(gwc_st["clusters"]) == 2
    assert sorted(sorted(c) for c in gwc_st["clusters"]) == [[0, 1, 2, 3], [4, 5]]
    assert np.allclose(W_gwc.sum(axis=1), 1.0)

    # 4. CFLGP gradient-profile SVD + K-Means + Hungarian cluster matching
    gp_st = init_cflgp_state(4, st0, pkeys, hkeys, num_clusters=2, last_layer_only=True, seed=42)
    d_p = gp_st["d_proj"]
    probe = np.zeros((d_p, 4), dtype=np.float64)
    probe[:, :2] = 1.0
    probe[:, 2:] = -1.0
    _, _, W_gp, up_aux, _ = cflgp_server_step(gp_st, [st0] * 4, probe, np.full(4, 0.25), round_idx=0, clustering_period=1)
    assert sorted(sorted(c) for c in gp_st["clusters"]) == [[0, 1], [2, 3]]
    assert up_aux == 4 * d_p * 4 and np.allclose(W_gp.sum(axis=1), 1.0)

