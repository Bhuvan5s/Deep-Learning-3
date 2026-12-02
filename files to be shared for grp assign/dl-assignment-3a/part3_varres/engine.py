"""Training and evaluation helpers shared by the Part 3 scripts (Questions 12, 14, 16, 17).

A "batch iterator" yields (x_uint8, y) pairs on the CPU; the helpers move one batch at a
time to the device and divide by 255, so the full datasets never live in GPU memory.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

from data import make_batches


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- batch iterators

def fixed_batches(X, y, batch_size, generator=None, shuffle=False):
    """Mini-batches of a single (n, 1, 28, 28) tensor."""
    order = torch.randperm(len(X), generator=generator) if shuffle else torch.arange(len(X))
    for start in range(0, len(X), batch_size):
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]


def varres_batches(varres, batch_size, generator=None, shuffle=False):
    """Mini-batches of the per-resolution dict; each batch has a single resolution."""
    for r, idx in make_batches(varres, batch_size, generator, shuffle):
        X, y = varres[r]
        yield X[idx], y[idx]


# ---------------------------------------------------------------- one epoch

def train_epoch(model, batches, optimizer, device):
    model.train()
    loss_sum, correct, seen = 0.0, 0, 0
    for xb, yb in batches:
        xb = xb.to(device).float() / 255.0
        yb = yb.to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(yb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        seen += len(yb)
    return loss_sum / seen, correct / seen


@torch.no_grad()
def evaluate(model, batches, device):
    """Return (mean loss, accuracy, number correct, number of examples)."""
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    for xb, yb in batches:
        xb = xb.to(device).float() / 255.0
        yb = yb.to(device)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(dim=1) == yb).sum().item()
        seen += len(yb)
    return loss_sum / seen, correct / seen, correct, seen


# ---------------------------------------------------------------- full training run

def fit(model, train_batches_fn, val_batches_fn, epochs, lr, device, seed, verbose=True):
    """Train with Adam and keep the epoch with the best VALIDATION accuracy.

    train_batches_fn(generator) -> batch iterator over the training data (shuffled)
    val_batches_fn()            -> batch iterator over the validation data

    Returns (history, best_state, best_epoch). history is a list of dicts; best_state is
    a CPU copy of the weights of the best epoch.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)       # created once, outside the epoch loop
    history, best_acc, best_state, best_epoch = [], -1.0, None, 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_batches_fn(generator), optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_batches_fn(), device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        if verbose:
            print(f"  epoch {epoch:2d}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return history, best_state, best_epoch
