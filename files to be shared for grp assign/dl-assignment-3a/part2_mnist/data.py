"""MNIST helpers for Questions 7-9: load everything into tensors, split, iterate in batches."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def collect_tensors(dataset, batch_size=1000):
    """Use a DataLoader once to turn a dataset into one image tensor and one label tensor."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    image_parts, label_parts = [], []
    for images, labels in loader:
        image_parts.append(images)
        label_parts.append(labels)
    return torch.cat(image_parts, dim=0), torch.cat(label_parts, dim=0)


def load_mnist_tensors(root=DEFAULT_DATA_DIR, split_seed=42):
    """Return X_train, y_train, X_val, y_val, X_test, y_test (all on the CPU).

    The 60 000 training images are split into 50 000 training and 10 000
    validation instances with a seeded random permutation. The same indices
    are applied to images and labels. The test set is not used for the split.
    """
    train_set = datasets.MNIST(root=str(root), train=True, download=True,
                               transform=transforms.ToTensor())
    test_set = datasets.MNIST(root=str(root), train=False, download=True,
                              transform=transforms.ToTensor())
    X_all, y_all = collect_tensors(train_set)
    X_test, y_test = collect_tensors(test_set)

    split_generator = torch.Generator().manual_seed(split_seed)
    indices = torch.randperm(len(X_all), generator=split_generator)
    train_indices, val_indices = indices[:50000], indices[50000:]

    return (X_all[train_indices], y_all[train_indices],
            X_all[val_indices], y_all[val_indices],
            X_test, y_test)


def training_batches(X, y, batch_size, generator):
    """One epoch of shuffled mini-batches. The last batch may be shorter.

    The generator is created once outside the epoch loop, so successive epochs
    get different but reproducible orderings.
    """
    order = torch.randperm(len(X), generator=generator)
    for start in range(0, len(X), batch_size):          # range with a step, see Q7 notes
        batch_indices = order[start:start + batch_size]  # slicing is forgiving at the end
        yield X[batch_indices], y[batch_indices]
