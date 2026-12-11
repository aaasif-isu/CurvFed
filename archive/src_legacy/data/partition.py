import numpy as np
from torch.utils.data import Dataset



class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label


def dataset_iid(dataset_or_len, num_users: int, seed: int = 42, max_samples_per_client=None):
    """Partition a dataset into `num_users` disjoint IID shards covering the dataset."""
    if isinstance(dataset_or_len, int):
        num_samples = dataset_or_len
    else:
        num_samples = len(dataset_or_len)

    if num_users <= 0:
        raise ValueError("num_users must be positive.")
    if num_samples < num_users:
        raise ValueError(f"Dataset size ({num_samples}) must be >= num_users ({num_users}).")

    rng = np.random.default_rng(seed)
    all_idxs = np.arange(num_samples, dtype=np.int64)
    rng.shuffle(all_idxs)
    splits = np.array_split(all_idxs, num_users)

    dict_users = {}
    for i in range(num_users):
        shard = splits[i].tolist()
        if max_samples_per_client is not None and len(shard) > max_samples_per_client:
            shard = shard[:max_samples_per_client]
        dict_users[i] = shard
    return dict_users


def dataset_noniid_dirichlet(
    labels,
    num_users,
    alpha,
    seed=42,
    min_samples_per_client=10,
    max_attempts=1000,
    max_samples_per_client=None,
):
    labels = np.asarray(labels, dtype=np.int64)
    class_ids = np.unique(labels)
    rng = np.random.default_rng(seed)

    for attempt in range(max_attempts):
        client_idcs = {i: [] for i in range(num_users)}
        for c in class_ids:
            class_indices = np.where(labels == c)[0]
            rng.shuffle(class_indices)

            proportions = rng.dirichlet(
                np.full(
                    num_users,
                    alpha,
                    dtype=np.float64,
                )
            )

            split_points = (
                np.cumsum(proportions)[:-1]
                * len(class_indices)
            ).astype(int)

            splits = np.split(class_indices, split_points)
            for i in range(num_users):
                client_idcs[i].extend(splits[i].tolist())

        lengths = [len(client_idcs[i]) for i in range(num_users)]
        if min(lengths) >= min_samples_per_client:
            for i in range(num_users):
                rng.shuffle(client_idcs[i])
                if max_samples_per_client is not None and len(client_idcs[i]) > max_samples_per_client:
                    client_idcs[i] = client_idcs[i][:max_samples_per_client]
            return client_idcs

    raise RuntimeError(
        f"Could not satisfy min_samples_per_client={min_samples_per_client} "
        f"after {max_attempts} attempts."
    )


def partition_client_indices(config, dataset_train, train_labels):
    """Partition training indices according to config (IID vs Dirichlet Non-IID)."""
    if config.iid_like:
        return dataset_iid(
            len(dataset_train),
            num_users=config.num_users,
            seed=config.seed,
            max_samples_per_client=config.max_samples_per_client,
        )
    return dataset_noniid_dirichlet(
        labels=train_labels,
        num_users=config.num_users,
        alpha=config.alpha,
        seed=config.seed,
        min_samples_per_client=min(10, max(1, len(dataset_train) // (config.num_users * 2))),
        max_samples_per_client=config.max_samples_per_client,
    )


def compute_label_histograms_and_tv(dict_users, train_labels, num_users: int, num_classes: int):
    """Compute per-client label counts, normalized histograms, and pairwise Total Variation matrix (0.5 * L1)."""
    train_labels = np.asarray(train_labels, dtype=np.int64)
    counts = np.zeros((num_users, num_classes), dtype=np.int64)
    histograms = np.zeros((num_users, num_classes), dtype=np.float64)

    for i in range(num_users):
        idxs = list(dict_users[i])
        if len(idxs) > 0:
            c = np.bincount(train_labels[idxs], minlength=num_classes)
            counts[i] = c
            histograms[i] = c.astype(np.float64) / float(c.sum())

    tv_matrix = np.zeros((num_users, num_users), dtype=np.float64)
    for i in range(num_users):
        for j in range(i + 1, num_users):
            tv = 0.5 * float(np.sum(np.abs(histograms[i] - histograms[j])))
            tv_matrix[i, j] = tv_matrix[j, i] = tv

    return counts, histograms, tv_matrix


def partition_personalized_test_indices(
    dict_users,
    train_labels,
    test_labels,
    num_users: int,
    num_classes: int,
    seed: int = 42,
):
    """Build each client's held-out test split in proportion to its own training class counts."""
    counts, histograms, _ = compute_label_histograms_and_tv(
        dict_users, train_labels, num_users, num_classes
    )
    test_labels = np.asarray(test_labels, dtype=np.int64)
    rng = np.random.default_rng(seed + 500)

    class_test_indices = {
        c: np.where(test_labels == c)[0] for c in range(num_classes)
    }
    target_split_size = max(1, len(test_labels) // max(1, num_users))
    all_test = np.arange(len(test_labels), dtype=np.int64)

    client_test_idcs = {i: [] for i in range(num_users)}
    for i in range(num_users):
        probs = histograms[i]
        pos_classes = [
            c for c in range(num_classes)
            if probs[c] > 0.0 and len(class_test_indices[c]) > 0
        ]
        if not pos_classes:
            client_test_idcs[i] = rng.choice(
                all_test, size=min(target_split_size, len(all_test)), replace=False
            ).tolist()
            continue

        # Cap client split size so no active class exceeds its available test pool,
        # preserving exact proportionality to counts[i, c] without replacement.
        max_unclipped_total = min(
            len(class_test_indices[c]) / float(probs[c]) for c in pos_classes
        )
        client_total = min(float(target_split_size), float(max_unclipped_total))

        sampled_for_client = []
        for c in pos_classes:
            n_c = int( np.round(client_total * float(probs[c])) )
            if n_c <= 0 and counts[i, c] > 0 and client_total * float(probs[c]) >= 0.5:
                n_c = 1
            n_c = min(n_c, len(class_test_indices[c]))
            if n_c > 0:
                chosen_c = rng.choice(class_test_indices[c], size=n_c, replace=False)
                sampled_for_client.extend(chosen_c.tolist())

        if len(sampled_for_client) == 0:
            dom_c = max(pos_classes, key=lambda c: probs[c])
            chosen_c = rng.choice(
                class_test_indices[dom_c],
                size=min(len(class_test_indices[dom_c]), max(1, target_split_size)),
                replace=False,
            )
            sampled_for_client.extend(chosen_c.tolist())

        rng.shuffle(sampled_for_client)
        client_test_idcs[i] = sampled_for_client

    return client_test_idcs


def build_generalized_test_indices(
    test_labels,
    num_classes: int,
    seed: int = 42,
    max_test_samples=None,
):
    """Construct a shared, approximately class-balanced test subset deterministically from `seed`.

    This function is independent of client training partitions, alpha, num_users, and method,
    and uses a dedicated local NumPy Generator so global RNG states are never modified.
    """
    test_labels = np.asarray(test_labels, dtype=np.int64)
    n_total = int(len(test_labels))
    if n_total == 0:
        return []
    if num_classes <= 0:
        raise ValueError("num_classes must be positive.")

    target_total = (
        min(n_total, int(max_test_samples))
        if max_test_samples is not None
        else n_total
    )
    if target_total <= 0:
        raise ValueError("max_test_samples must be positive when provided.")

    rng = np.random.default_rng(int(seed) + 999)
    class_indices = {
        c: np.where(test_labels == c)[0] for c in range(num_classes)
    }
    avail = np.array([len(class_indices[c]) for c in range(num_classes)], dtype=np.int64)

    # Water-filling stratified allocation across classes so class counts are as balanced
    # as possible while respecting per-class availability and summing to `target_total`.
    alloc = np.zeros(num_classes, dtype=np.int64)
    remaining = int(min(target_total, int(avail.sum())))

    while remaining > 0:
        eligible = [c for c in range(num_classes) if alloc[c] < avail[c]]
        if not eligible:
            break
        k = len(eligible)
        base = remaining // k
        rem = remaining % k
        if base == 0:
            for c in eligible[:rem]:
                alloc[c] += 1
            remaining = 0
            break

        added = 0
        for idx, c in enumerate(eligible):
            want = base + (1 if idx < rem else 0)
            give = int(min(want, int(avail[c] - alloc[c])))
            alloc[c] += give
            added += give
        if added <= 0:
            break
        remaining -= added

    sampled_indices = []
    for c in range(num_classes):
        n_c = int(alloc[c])
        if n_c > 0:
            chosen_c = rng.choice(class_indices[c], size=n_c, replace=False)
            sampled_indices.extend(int(x) for x in chosen_c.tolist())

    # If any labels fell outside 0..num_classes-1 and remaining > 0, top up from remaining pool
    if len(sampled_indices) < target_total:
        chosen_set = set(sampled_indices)
        leftover = np.array(
            [idx for idx in range(n_total) if idx not in chosen_set], dtype=np.int64
        )
        need = min(target_total - len(sampled_indices), len(leftover))
        if need > 0:
            extra = rng.choice(leftover, size=int(need), replace=False)
            sampled_indices.extend(int(x) for x in extra.tolist())

    return sorted(sampled_indices)


