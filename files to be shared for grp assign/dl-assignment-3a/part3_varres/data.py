"""Data helpers for the mnist-varres dataset (Questions 12-17).

The dataset (images of 32x32, 48x48 or 64x64 in class folders) is downloaded from
https://dlvu.github.io/data/mnist-varres.tgz into <repo>/data/ if it is not there yet,
or you can point --data-dir at a folder you already extracted.

Everything is loaded into memory ONCE (as uint8 tensors, /255 at batch time) and
cached in a .pt file, so later runs start in seconds.
"""
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
DATA_URL = "https://dlvu.github.io/data/mnist-varres.tgz"


# --------------------------------------------------------------------------- download

def _safe_extract(archive, dest):
    dest = Path(dest).resolve()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if dest != target and dest not in target.parents:
                raise RuntimeError(f"unsafe path in archive: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"links are not allowed in the archive: {member.name}")
        tar.extractall(dest)


def _find_dir(root, names):
    for path in sorted(Path(root).rglob("*")):
        if path.is_dir() and path.name in names:
            return path
    return None


def get_split_dirs(data_dir=DEFAULT_DATA_DIR, download=True):
    """Return (train_dir, test_dir): the 'train' and 'test' folders below data_dir."""
    data_dir = Path(data_dir)
    train_dir = _find_dir(data_dir, {"train", "training"}) if data_dir.exists() else None
    test_dir = _find_dir(data_dir, {"test", "testing"}) if data_dir.exists() else None
    if (train_dir is None or test_dir is None) and download:
        data_dir.mkdir(parents=True, exist_ok=True)
        archive = data_dir / "mnist-varres.tgz"
        if not archive.exists():
            print("downloading", DATA_URL)
            urllib.request.urlretrieve(DATA_URL, archive)
        print("extracting", archive)
        _safe_extract(archive, data_dir)
        train_dir = _find_dir(data_dir, {"train", "training"})
        test_dir = _find_dir(data_dir, {"test", "testing"})
    if train_dir is None or test_dir is None:
        raise FileNotFoundError(
            f"could not find 'train' and 'test' folders below {data_dir}. "
            f"Download {DATA_URL}, extract it and pass --data-dir.")
    return train_dir, test_dir


# --------------------------------------------------------------------------- loading

def load_split(split_dir, small_size=28, cache_path=None):
    """Load every image of an ImageFolder-style directory into memory.

    Returns a dict with
        y      (N,)               labels
        res    (N,)               side length of each image (32, 48 or 64)
        pos    (N,)               position of each image inside its resolution bucket
        small  (N,1,28,28) uint8  Grayscale(1) + Resize((28,28)), for Questions 12 and 17
        native {r: (n_r,1,r,r) uint8}  original resolution, for Questions 14-17
    """
    if cache_path is not None and Path(cache_path).exists():
        return torch.load(cache_path)

    dataset = datasets.ImageFolder(str(split_dir))              # transform=None: PIL images
    if dataset.classes != [str(d) for d in range(10)]:
        print("warning: class folders are", dataset.classes, "- labels follow this order")
    resize = transforms.Resize((small_size, small_size))

    ys, resolutions, positions, small = [], [], [], []
    buckets = {}
    for path, label in dataset.samples:
        with Image.open(path) as image:
            image = image.convert("L")                          # same as Grayscale(1)
            width, height = image.size
            assert width == height, f"expected square images, got {image.size} in {path}"
            native = torch.from_numpy(np.array(image, dtype=np.uint8)).unsqueeze(0)
            shrunk = torch.from_numpy(np.array(resize(image), dtype=np.uint8)).unsqueeze(0)
        bucket = buckets.setdefault(width, [])
        ys.append(label)
        resolutions.append(width)
        positions.append(len(bucket))
        small.append(shrunk)
        bucket.append(native)

    data = {
        "y": torch.tensor(ys),
        "res": torch.tensor(resolutions),
        "pos": torch.tensor(positions),
        "small": torch.stack(small),
        "native": {r: torch.stack(v) for r, v in sorted(buckets.items())},
    }
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache_path)
    return data


def load_dataset(data_dir=DEFAULT_DATA_DIR):
    """Load (and cache) the train and test split. Returns (train_raw, test_raw)."""
    train_dir, test_dir = get_split_dirs(data_dir)
    cache_dir = Path(data_dir)
    train_raw = load_split(train_dir, cache_path=cache_dir / "cache_varres_train.pt")
    test_raw = load_split(test_dir, cache_path=cache_dir / "cache_varres_test.pt")
    return train_raw, test_raw


def train_val_indices(n, val_fraction=0.1, seed=42):
    """Reproducible random split of range(n) into (train_indices, val_indices)."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = int(round(n * val_fraction))
    return order[n_val:], order[:n_val]


def select_subset(raw, indices):
    """Pick images by index. Returns (small, varres):

    small  = (X (n,1,28,28) uint8, y (n,))
    varres = {r: (X (n_r,1,r,r) uint8, y (n_r,))}  one entry per resolution
    """
    indices = torch.as_tensor(indices)
    y = raw["y"][indices]
    small = (raw["small"][indices], y)
    res = raw["res"][indices]
    varres = {}
    for r, X in raw["native"].items():
        chosen = indices[res == r]
        if len(chosen) > 0:
            varres[r] = (X[raw["pos"][chosen]], raw["y"][chosen])
    return small, varres


# --------------------------------------------------------------------------- batching

def make_batches(varres, batch_size, generator=None, shuffle=True):
    """List of (resolution, indices) pairs; every batch comes from ONE resolution.

    With shuffle=True the images inside every resolution are shuffled and the
    list of batches is shuffled too, so the three resolutions are interleaved.
    """
    batches = []
    for r, (_, y) in varres.items():
        order = torch.randperm(len(y), generator=generator) if shuffle else torch.arange(len(y))
        for start in range(0, len(y), batch_size):
            batches.append((r, order[start:start + batch_size]))
    if shuffle:
        permutation = torch.randperm(len(batches), generator=generator).tolist()
        batches = [batches[i] for i in permutation]
    return batches
