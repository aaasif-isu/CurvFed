"""Client data partitioning and label-distribution utilities.

Preserves exact RNG parity for `capped_dirichlet` with YinHonb/pFedCCG (`Data/data_partition.py`).
"""

from typing import Dict, List, Tuple

import numpy as np


SUPPORTED_PARTITIONS = ("capped_dirichlet", "dirichlet", "iid")


def partition_capped_dirichlet(
    train_label: np.ndarray,
    n_parties: int,
    beta: float,
    min_require_size: int = 10,
) -> Tuple[Dict[int, List[int]], np.ndarray, np.ndarray]:
    """Exact match to YinHonb/pFedCCG/Data/data_partition.py (`partition == 'noniid'`)."""
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0 for capped_dirichlet, got {beta}.")
    N = int(train_label.shape[0])
    K = int(train_label.max() + 1)
    min_require = min(int(min_require_size), max(1, N // max(n_parties, 1)))
    min_size = 0
    idx_batch: List[List[int]] = []

    while min_size < min_require:
        idx_batch = [[] for _ in range(n_parties)]
        for k in range(K):
            idx_k = np.where(train_label == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(beta, n_parties))
            proportions = np.array(
                [p * (len(idx_j) < N / n_parties) for p, idx_j in zip(proportions, idx_batch)]
            )
            proportions = proportions / proportions.sum()
            split_pts = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            idx_batch = [
                idx_j + idx.tolist()
                for idx_j, idx in zip(idx_batch, np.split(idx_k, split_pts))
            ]
            min_size = min(len(idx_j) for idx_j in idx_batch)

    net_dataidx_map: Dict[int, List[int]] = {}
    cls_counts = np.zeros((n_parties, K), dtype=np.int64)
    for j in range(n_parties):
        np.random.shuffle(idx_batch[j])
        net_dataidx_map[j] = idx_batch[j]
        cls_counts[j] = np.bincount(train_label[idx_batch[j]], minlength=K)

    dists = cls_counts.astype(np.float64) / np.maximum(cls_counts.sum(axis=1, keepdims=True), 1.0)
    return net_dataidx_map, cls_counts, dists


def partition_dirichlet(
    train_label: np.ndarray,
    n_parties: int,
    beta: float,
    min_require_size: int = 10,
    max_attempts: int = 1000,
) -> Tuple[Dict[int, List[int]], np.ndarray, np.ndarray]:
    """Standard uncapped class-wise Dirichlet partitioning."""
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0 for dirichlet, got {beta}.")
    N = int(train_label.shape[0])
    K = int(train_label.max() + 1)
    min_require = min(int(min_require_size), max(1, N // max(n_parties, 1)))

    for _ in range(max_attempts):
        idx_batch: List[List[int]] = [[] for _ in range(n_parties)]
        for k in range(K):
            idx_k = np.where(train_label == k)[0].copy()
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(beta, n_parties))
            split_pts = (np.cumsum(proportions)[:-1] * len(idx_k)).astype(int)
            for j, split in enumerate(np.split(idx_k, split_pts)):
                idx_batch[j].extend(split.tolist())

        if min(len(x) for x in idx_batch) >= min_require:
            net_dataidx_map: Dict[int, List[int]] = {}
            cls_counts = np.zeros((n_parties, K), dtype=np.int64)
            for j in range(n_parties):
                np.random.shuffle(idx_batch[j])
                net_dataidx_map[j] = idx_batch[j]
                cls_counts[j] = np.bincount(train_label[idx_batch[j]], minlength=K)
            dists = cls_counts.astype(np.float64) / np.maximum(cls_counts.sum(axis=1, keepdims=True), 1.0)
            return net_dataidx_map, cls_counts, dists

    raise RuntimeError(f"Failed min_require_size={min_require} after {max_attempts} attempts.")


def partition_iid(
    train_label: np.ndarray,
    n_parties: int,
) -> Tuple[Dict[int, List[int]], np.ndarray, np.ndarray]:
    """Uniform random disjoint IID partitioning across `n_parties` clients."""
    N = int(train_label.shape[0])
    if n_parties <= 0 or N < n_parties:
        raise ValueError(f"Invalid n_parties={n_parties} for dataset size {N}.")
    K = int(train_label.max() + 1)
    all_idxs = np.arange(N, dtype=np.int64)
    np.random.shuffle(all_idxs)
    splits = np.array_split(all_idxs, n_parties)

    net_dataidx_map: Dict[int, List[int]] = {}
    cls_counts = np.zeros((n_parties, K), dtype=np.int64)
    for j in range(n_parties):
        idxs = splits[j].tolist()
        net_dataidx_map[j] = idxs
        cls_counts[j] = np.bincount(train_label[idxs], minlength=K)

    dists = cls_counts.astype(np.float64) / np.maximum(cls_counts.sum(axis=1, keepdims=True), 1.0)
    return net_dataidx_map, cls_counts, dists


def partition_dataset(
    partition: str,
    train_labels: np.ndarray,
    n_parties: int,
    beta: float = 0.2,
    min_require_size: int = 10,
) -> Tuple[Dict[int, List[int]], np.ndarray, np.ndarray]:
    mode = str(partition).strip().lower()
    if mode == "capped_dirichlet":
        return partition_capped_dirichlet(train_labels, n_parties, float(beta), min_require_size)
    if mode == "dirichlet":
        return partition_dirichlet(train_labels, n_parties, float(beta), min_require_size)
    if mode == "iid":
        return partition_iid(train_labels, n_parties)
    raise ValueError(f"Unsupported partition '{partition}'. Supported: {list(SUPPORTED_PARTITIONS)}.")


def compute_tv_matrix(histograms: np.ndarray) -> np.ndarray:
    """Compute symmetric pairwise Total Variation distance matrix 0.5 * ||d_i - d_j||_1."""
    n = histograms.shape[0]
    tv = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            v = 0.5 * float(np.sum(np.abs(histograms[i] - histograms[j])))
            tv[i, j] = tv[j, i] = v
    return tv
