"""Image classification dataset loaders and cached tensor test loaders.

Supports: cifar10 (exact YinHonb/pFedCCG transforms), cifar100, mnist, fashion_mnist.
"""

import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.datasets import CIFAR10, CIFAR100, MNIST, FashionMNIST


DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "cifar10": {"num_classes": 10, "input_channels": 3, "subdir": "CIFAR10", "cls": CIFAR10},
    "cifar100": {"num_classes": 100, "input_channels": 3, "subdir": "CIFAR100", "cls": CIFAR100},
    "mnist": {"num_classes": 10, "input_channels": 1, "subdir": "MNIST", "cls": MNIST},
    "fashion_mnist": {"num_classes": 10, "input_channels": 1, "subdir": "FashionMNIST", "cls": FashionMNIST},
}


class ArrayDataset(Dataset):
    """NumPy image/label wrapper matching YinHonb/pFedCCG `Cifar_Truncated`."""

    def __init__(self, data: np.ndarray, labels: np.ndarray, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __getitem__(self, index: int):
        img, target = self.data[index], int(self.labels[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, target

    def __len__(self) -> int:
        return len(self.data)


def get_dataset_spec(dataset_name: str) -> Dict[str, Any]:
    key = str(dataset_name).strip().lower()
    if key not in DATASET_SPECS:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Supported: {sorted(DATASET_SPECS.keys())}."
        )
    return DATASET_SPECS[key]


def resolve_dataset_dir(data_root: str, dataset_name: str) -> str:
    spec = get_dataset_spec(dataset_name)
    subdir = str(spec["subdir"])
    root_path = Path(data_root)
    if root_path.name.lower() == subdir.lower():
        return str(root_path)
    return os.path.join(str(data_root), subdir)


def get_dataset_transforms(dataset_name: str) -> Tuple[Any, Any]:
    key = str(dataset_name).strip().lower()
    get_dataset_spec(key)

    if key == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        tr = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        te = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return tr, te

    if key == "cifar100":
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        tr = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        te = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return tr, te

    if key == "mnist":
        norm = transforms.Normalize((0.1307,), (0.3081,))
        return transforms.Compose([transforms.ToTensor(), norm]), transforms.Compose([transforms.ToTensor(), norm])

    if key == "fashion_mnist":
        norm = transforms.Normalize((0.2860,), (0.3530,))
        tr = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            norm,
        ])
        return tr, transforms.Compose([transforms.ToTensor(), norm])

    raise ValueError(f"Unsupported dataset '{dataset_name}'.")


def _extract_numpy_arrays(raw_ds) -> Tuple[np.ndarray, np.ndarray]:
    images = raw_ds.data.numpy() if torch.is_tensor(raw_ds.data) else np.asarray(raw_ds.data)
    labels = (
        raw_ds.targets.numpy().astype(np.int64)
        if torch.is_tensor(raw_ds.targets)
        else np.asarray(raw_ds.targets, dtype=np.int64)
    )
    return images, labels


def load_raw_dataset(
    dataset_name: str,
    data_root: str = "data",
    download: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any]:
    """Load raw train/test numpy arrays plus train/test transforms."""
    key = str(dataset_name).strip().lower()
    spec = get_dataset_spec(key)
    ds_dir = resolve_dataset_dir(data_root, key)
    ds_cls = spec["cls"]

    raw_train = ds_cls(ds_dir, train=True, download=download)
    raw_test = ds_cls(ds_dir, train=False, download=download)
    train_images, train_labels = _extract_numpy_arrays(raw_train)
    test_images, test_labels = _extract_numpy_arrays(raw_test)
    transform_train, transform_test = get_dataset_transforms(key)
    return train_images, train_labels, test_images, test_labels, transform_train, transform_test


def materialize_test_loader(
    test_ds: Dataset,
    batch_size: int = 512,
    pin_memory: bool = False,
) -> DataLoader:
    """Pre-transform and cache deterministic test tensors once in memory."""
    loader = DataLoader(test_ds, batch_size=1024, shuffle=False)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return DataLoader(
        TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0)),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )
