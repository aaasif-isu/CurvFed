"""Layer-Wise Empirical-Bayes Collaboration (LEBC-LF and LEBC-CW).

Cross-round Empirical-Bayes block-wise shrinkage using consecutive-round centered
innovations on the server (zero extra client compute, zero extra round-trips):
  - LEBC-LF: strictly label-free; shrinks each block l toward global mean with gamma_l^EB = 1 - rho_l.
  - LEBC-CW: uses round-0 class counts n_{j,c} for class-wise head prototype mean bar_w_c^cw
    and unequal-sample EB shrinkage gamma_{i,c}^EB, retaining local classifier bias b_{i,c}.
  - Round-1 initialization (no prior innovation): rho_l(1) = 0, gamma_l^EB(1) = 1 for all blocks.
"""

import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def group_param_keys_by_block(param_keys: List[str]) -> "OrderedDict[str, List[str]]":
    """Group trainable parameter keys into architectural blocks (e.g. base.layer1..4, classifier)."""
    blocks: "OrderedDict[str, List[str]]" = OrderedDict()
    for k in param_keys:
        parts = k.split(".")
        if len(parts) >= 2 and parts[0] == "base":
            bname = f"{parts[0]}.{parts[1]}"
        else:
            bname = parts[0]
        blocks.setdefault(bname, []).append(k)
    return blocks


def compute_block_eb_stats(
    prev_states: List[dict],
    local_states: List[dict],
    param_keys: List[str],
    q: np.ndarray,
    prev_centered_innov: Optional[Dict[str, torch.Tensor]] = None,
    prev_vtot: Optional[Dict[str, float]] = None,
    eps: float = 1e-18,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], Dict[str, Dict[str, float]], Dict[str, float]]:
    """Compute centered block innovations, cross-round persistence rho_l, and EB shrinkage gamma_l.

    Round-1 initialization (when `prev_centered_innov is None`):
      rho_l = 0.0, gamma_l = 1.0 for every block l.
    Zero-variance / zero-innovation-norm handling:
      If V_tot,l(t) <= eps or V_tot,l(t-1) <= eps, sets rho_l = 0.0 and gamma_l = 1.0.
    """
    t0 = time.perf_counter()
    n = len(local_states)
    if len(prev_states) != n:
        raise ValueError(f"prev_states ({len(prev_states)}) and local_states ({n}) length mismatch.")
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if q_arr.size != n or np.any(q_arr <= 0.0):
        raise ValueError("q must be strictly positive with length N.")
    q_arr = q_arr / np.sum(q_arr)
    qt = torch.from_numpy(q_arr).to(torch.float64)

    blocks = group_param_keys_by_block(param_keys)
    curr_centered: Dict[str, torch.Tensor] = {}
    curr_vtot: Dict[str, float] = {}
    block_stats: Dict[str, Dict[str, float]] = {}
    total_innov_bytes = 0

    for bname, keys in blocks.items():
        deltas = torch.stack(
            [
                torch.cat(
                    [
                        (
                            local_states[i][k].detach().cpu().to(torch.float32)
                            - prev_states[i][k].detach().cpu().to(torch.float32)
                        ).reshape(-1)
                        for k in keys
                    ]
                )
                for i in range(n)
            ],
            dim=0,
        )

        d_f64 = deltas.to(torch.float64)
        innov_norms = torch.linalg.vector_norm(d_f64, dim=1)
        num_zero = int((innov_norms == 0.0).sum().item())

        d_mean = (qt[:, None] * d_f64).sum(dim=0, keepdim=True)
        d_cent_f64 = d_f64 - d_mean
        v_tot = float((qt * (d_cent_f64 ** 2).sum(dim=1)).sum().item())

        if prev_centered_innov is None or bname not in prev_centered_innov:
            cov = 0.0
            raw_corr = 0.0
            rho_l = 0.0
            gamma_l = 1.0
        else:
            prev_c = prev_centered_innov[bname].to(torch.float64)
            v_prev = (
                float(prev_vtot[bname])
                if (prev_vtot is not None and bname in prev_vtot)
                else float((qt * (prev_c ** 2).sum(dim=1)).sum().item())
            )
            if v_tot <= eps or v_prev <= eps:
                cov = 0.0
                raw_corr = 0.0
                rho_l = 0.0
                gamma_l = 1.0
            else:
                cov = float((qt * (d_cent_f64 * prev_c).sum(dim=1)).sum().item())
                raw_corr = cov / float(np.sqrt(v_tot * v_prev))
                rho_l = float(np.clip(raw_corr, 0.0, 1.0))
                gamma_l = float(1.0 - rho_l)

        self_weights = (1.0 - gamma_l) + gamma_l * q_arr
        row_sq_sum = (
            (1.0 - gamma_l) ** 2
            + 2.0 * gamma_l * (1.0 - gamma_l) * q_arr
            + (gamma_l ** 2) * float(np.sum(q_arr ** 2))
        )
        neff = 1.0 / np.maximum(row_sq_sum, 1e-12)

        d_cent_f32 = d_cent_f64.to(torch.float32)
        curr_centered[bname] = d_cent_f32
        curr_vtot[bname] = v_tot
        total_innov_bytes += d_cent_f32.numel() * d_cent_f32.element_size()

        block_stats[bname] = {
            "num_params": int(deltas.shape[1]),
            "v_tot": v_tot,
            "cov": cov,
            "raw_corr": raw_corr,
            "persistence_rho": rho_l,
            "shrinkage_gamma": gamma_l,
            "spectral_gap": gamma_l,
            "self_weight_mean": float(np.mean(self_weights)),
            "self_weight_med": float(np.median(self_weights)),
            "self_weight_min": float(np.min(self_weights)),
            "neff_med": float(np.median(neff)),
            "num_zero_innov": num_zero,
        }

    elapsed = time.perf_counter() - t0
    meta = {
        "eb_stats_time_sec": float(elapsed),
        "innov_state_mb": float(total_innov_bytes) / (1024.0 ** 2),
    }
    return curr_centered, curr_vtot, block_stats, meta


def compute_classwise_shrinkage_matrix(
    class_counts: np.ndarray,
    gamma_cls: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute class-wise prototype weights P_cw (N, C) and shrinkage gamma_ic (N, C).

    - P_cw[j, c] = n_{j,c} / sum_k n_{k,c} if N_c > 0 (caller fills q fallback if N_c == 0).
    - Boundary cases for gamma_cls in [0, 1]:
        * gamma_cls >= 1.0: gamma_ic = 1.0 for all (i, c).
        * gamma_cls <= 0.0: gamma_ic = 0.0 if n_{i,c} > 0, else 1.0 (absent class).
        * 0 < gamma_cls < 1: r = gamma_cls / (1 - gamma_cls),
            gamma_ic = (n_bar_c * r) / (n_{i,c} + n_bar_c * r), or 1.0 if n_bar_c == 0.
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    if counts.ndim != 2 or np.any(counts < 0.0):
        raise ValueError(f"class_counts must be nonnegative 2D (N, C), got shape {counts.shape}.")
    n, num_classes = counts.shape
    N_c = counts.sum(axis=0)
    n_bar_c = N_c / float(max(n, 1))

    P_cw = np.zeros((n, num_classes), dtype=np.float64)
    for c in range(num_classes):
        if N_c[c] > 0.0:
            P_cw[:, c] = counts[:, c] / N_c[c]

    g = float(np.clip(gamma_cls, 0.0, 1.0))
    gamma_ic = np.ones((n, num_classes), dtype=np.float64)
    if g >= 1.0:
        return P_cw, gamma_ic
    if g <= 0.0:
        gamma_ic[counts > 0.0] = 0.0
        return P_cw, gamma_ic

    r_cls = g / (1.0 - g)
    for c in range(num_classes):
        if n_bar_c[c] <= 0.0:
            gamma_ic[:, c] = 1.0
        else:
            denom = counts[:, c] + n_bar_c[c] * r_cls
            gamma_ic[:, c] = (n_bar_c[c] * r_cls) / denom
    return P_cw, gamma_ic


def lebc_aggregate_models(
    prev_states: List[dict],
    local_states: List[dict],
    param_keys: List[str],
    q: np.ndarray,
    mode: str = "lebc_lf",
    class_counts: Optional[np.ndarray] = None,
    prev_centered_innov: Optional[Dict[str, torch.Tensor]] = None,
    prev_vtot: Optional[Dict[str, float]] = None,
    classifier_block: str = "classifier",
    classifier_weight_key: str = "classifier.weight",
    classifier_bias_key: str = "classifier.bias",
) -> Tuple[dict, List[dict], Dict[str, torch.Tensor], Dict[str, float], Dict[str, Dict[str, float]], Dict[str, float]]:
    """Run one server aggregation step of LEBC-LF or LEBC-CW."""
    mode = mode.strip().lower()
    if mode not in ("lebc_lf", "lebc_cw"):
        raise ValueError(f"Unsupported LEBC mode: {mode}. Expected 'lebc_lf' or 'lebc_cw'.")
    if mode == "lebc_cw" and class_counts is None:
        raise ValueError("LEBC-CW requires class_counts of shape (N, C).")

    t_total = time.perf_counter()
    n = len(local_states)
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    q_arr = q_arr / np.sum(q_arr)
    q_t32 = torch.from_numpy(q_arr.astype(np.float32))

    curr_centered, curr_vtot, block_stats, eb_meta = compute_block_eb_stats(
        prev_states=prev_states,
        local_states=local_states,
        param_keys=param_keys,
        q=q_arr,
        prev_centered_innov=prev_centered_innov,
        prev_vtot=prev_vtot,
    )

    t_agg = time.perf_counter()
    blocks = group_param_keys_by_block(param_keys)
    key_to_block = {k: b for b, ks in blocks.items() for k in ks}
    all_keys = list(local_states[0].keys())

    global_state: dict = {}
    pers_states: List[dict] = [{} for _ in range(n)]

    cw_meta: Dict[str, float] = {}
    P_cw_t = None
    gamma_ic_t = None
    if mode == "lebc_cw":
        if classifier_block not in block_stats:
            raise ValueError(f"Classifier block '{classifier_block}' not found in {list(block_stats.keys())}.")
        counts_arr = np.asarray(class_counts, dtype=np.float64)
        gamma_cls = float(block_stats[classifier_block]["shrinkage_gamma"])
        P_cw, gamma_ic = compute_classwise_shrinkage_matrix(counts_arr, gamma_cls)
        N_c_zero_mask = counts_arr.sum(axis=0) <= 0.0
        for c in np.where(N_c_zero_mask)[0]:
            P_cw[:, c] = q_arr
        P_cw_t = torch.from_numpy(P_cw.astype(np.float32))
        gamma_ic_t = torch.from_numpy(gamma_ic.astype(np.float32))

        active_mask = counts_arr > 0.0
        absent_mask = ~active_mask
        cw_meta = {
            "cw_gamma_active_mean": float(gamma_ic[active_mask].mean()) if np.any(active_mask) else float("nan"),
            "cw_gamma_absent_mean": float(gamma_ic[absent_mask].mean()) if np.any(absent_mask) else float("nan"),
            "cw_num_global_absent_classes": int(np.sum(N_c_zero_mask)),
        }

    for k in all_keys:
        t0 = local_states[0][k]
        if not torch.is_floating_point(t0):
            global_state[k] = t0.detach().cpu().clone()
            for i in range(n):
                pers_states[i][k] = local_states[i][k].detach().cpu().clone()
            continue

        stacked = torch.stack(
            [local_states[i][k].detach().cpu().to(torch.float32) for i in range(n)], dim=0
        )
        glob_t = (q_t32 @ stacked.reshape(n, -1)).reshape_as(t0)

        if mode == "lebc_cw" and k == classifier_weight_key:
            bar_w_cw = torch.einsum("nc,ncd->cd", P_cw_t, stacked)
            global_state[k] = bar_w_cw.to(dtype=t0.dtype).clone()
            g_exp = gamma_ic_t.unsqueeze(-1)
            pers_all = (1.0 - g_exp) * stacked + g_exp * bar_w_cw.unsqueeze(0)
            for i in range(n):
                pers_states[i][k] = pers_all[i].to(dtype=t0.dtype).clone()
        elif mode == "lebc_cw" and k == classifier_bias_key:
            global_state[k] = glob_t.to(dtype=t0.dtype).clone()
            for i in range(n):
                pers_states[i][k] = local_states[i][k].detach().cpu().clone()
        else:
            global_state[k] = glob_t.to(dtype=t0.dtype).clone()
            bname = key_to_block.get(k, None)
            gamma_l = float(block_stats[bname]["shrinkage_gamma"]) if bname is not None else 1.0
            pers_all = (1.0 - gamma_l) * stacked + gamma_l * glob_t.unsqueeze(0)
            for i in range(n):
                pers_states[i][k] = pers_all[i].to(dtype=t0.dtype).clone()

    agg_sec = time.perf_counter() - t_agg
    total_sec = time.perf_counter() - t_total
    meta = {
        **eb_meta,
        **cw_meta,
        "lebc_agg_time_sec": float(agg_sec),
        "lebc_total_time_sec": float(total_sec),
    }
    return global_state, pers_states, curr_centered, curr_vtot, block_stats, meta

