"""Question 14: load mnist-varres as three tensors and train with an inner loop over resolutions.

The images are grouped by resolution (32x32, 48x48, 64x64) into three tensors. Every batch
contains images of ONE resolution. The list of batches is built and shuffled at the start
of each epoch, so the loop alternates between the resolutions instead of training on one
resolution for a long stretch.

If almost every image had its own resolution (answer in the report), one would bucket by
similar size and pad or crop inside a batch, resize each batch to a random common size, or
use batch size 1 with gradient accumulation.

Run:   python q14_varres_training.py
Quick: python q14_varres_training.py --limit 2000 --epochs 2
"""
import argparse

import torch
import torch.nn.functional as F

from data import (DEFAULT_DATA_DIR, load_dataset, make_batches, select_subset,
                  train_val_indices)
from engine import evaluate, get_device, set_seed, varres_batches
from model import VarResCNN, count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--channels", type=int, default=81, help="N, the width of the last conv layer")
    parser.add_argument("--pooling", choices=["max", "mean"], default="max")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = get_device()
    print("device:", device)
    train_raw, _ = load_dataset(args.data_dir)

    counts = {int(r): int((train_raw["res"] == r).sum()) for r in train_raw["native"]}
    print("training images per resolution:", counts, "| total:", sum(counts.values()))

    train_idx, val_idx = train_val_indices(len(train_raw["y"]), 0.1, args.split_seed)
    if args.limit:
        train_idx, val_idx = train_idx[:args.limit], val_idx[:args.limit]
    _, train_data = select_subset(train_raw, train_idx)
    _, val_data = select_subset(train_raw, val_idx)
    for r, (X, y) in train_data.items():
        print(f"  {r}x{r}: X {tuple(X.shape)}, y {tuple(y.shape)}")

    set_seed(args.seed)
    model = VarResCNN(args.channels, args.pooling).to(device)
    print(f"VarResCNN(N={args.channels}, {args.pooling} pooling): {count_parameters(model)} parameters")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        model.train()
        # one batch list per epoch: (resolution, indices), shuffled across the three resolutions
        for r, idx in make_batches(train_data, args.batch_size, generator, shuffle=True):
            X, y = train_data[r]
            xb = X[idx].to(device).float() / 255.0
            yb = y[idx].to(device)
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        _, val_acc, _, _ = evaluate(model, varres_batches(val_data, 1000), device)
        print(f"epoch {epoch}: last batch loss {loss.item():.4f}, validation accuracy {val_acc:.4f}")


if __name__ == "__main__":
    main()
