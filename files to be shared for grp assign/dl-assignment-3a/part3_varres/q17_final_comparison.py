"""Question 17: tune both networks, then compare their TEST accuracy.

Fixed network:    FixedResCNN, images resized to 28x28 (Question 12), 29 066 parameters.
Variable network: VarResCNN with N = 81 and the pooling chosen in Question 16, 29 029 parameters.

For each network the learning rate is chosen on a 10% validation split (best validation
accuracy over epochs and learning rates). The selected checkpoint is then evaluated ONCE
on the test set. No data augmentation is used for either network.

Run:   python q17_final_comparison.py --pooling max
       python q17_final_comparison.py --pooling mean --epochs 8
Quick: python q17_final_comparison.py --limit 2000 --epochs 2 --lrs 1e-3
"""
import argparse
import csv

import torch

from data import (DEFAULT_DATA_DIR, RESULTS_DIR, load_dataset, select_subset,
                  train_val_indices)
from engine import evaluate, fit, fixed_batches, get_device, set_seed, varres_batches
from model import FixedResCNN, VarResCNN, count_parameters


def tune_and_test(name, make_model, train_fn, val_fn, test_fn, lrs, args, device):
    """Try every learning rate, keep the best validation checkpoint, test it once."""
    best = {"val_acc": -1.0}
    for lr in lrs:
        print(f"\n== {name}, lr = {lr:g} ==")
        set_seed(args.seed)
        model = make_model().to(device)
        history, state, epoch = fit(model, train_fn, val_fn, args.epochs, lr, device, args.seed)
        val_acc = history[epoch - 1]["val_acc"]
        print(f"  best epoch {epoch}, validation accuracy {val_acc:.4f}")
        if val_acc > best["val_acc"]:
            best = {"val_acc": val_acc, "lr": lr, "epoch": epoch, "state": state}

    model = make_model().to(device)
    model.load_state_dict(best["state"])
    _, test_acc, correct, total = evaluate(model, test_fn(), device)
    print(f"\n{name}: best lr {best['lr']:g} (epoch {best['epoch']}, "
          f"validation accuracy {best['val_acc']:.4f}) -> test accuracy {test_acc:.4f} ({correct}/{total})")
    return {"network": name, "parameters": count_parameters(model), "best_lr": best["lr"],
            "best_epoch": best["epoch"], "validation_accuracy": round(best["val_acc"], 4),
            "test_accuracy": round(test_acc, 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--pooling", choices=["max", "mean"], default="max",
                        help="global pooling chosen in Question 16")
    parser.add_argument("--channels", type=int, default=81)
    parser.add_argument("--lrs", type=float, nargs="+", default=[3e-3, 1e-3, 3e-4])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = get_device()
    print("device:", device)
    train_raw, test_raw = load_dataset(args.data_dir)

    train_idx, val_idx = train_val_indices(len(train_raw["y"]), 0.1, args.split_seed)
    test_idx = torch.arange(len(test_raw["y"]))
    if args.limit:
        train_idx, val_idx, test_idx = train_idx[:args.limit], val_idx[:args.limit], test_idx[:args.limit]

    # the same images (same indices) feed both networks, at 28x28 or at their original resolution
    (Xs_tr, ys_tr), var_tr = select_subset(train_raw, train_idx)
    (Xs_va, ys_va), var_va = select_subset(train_raw, val_idx)
    (Xs_te, ys_te), var_te = select_subset(test_raw, test_idx)

    results = [
        tune_and_test(
            "Fixed (Resize to 28x28)", FixedResCNN,
            lambda g: fixed_batches(Xs_tr, ys_tr, args.batch_size, g, shuffle=True),
            lambda: fixed_batches(Xs_va, ys_va, 1000),
            lambda: fixed_batches(Xs_te, ys_te, 1000),
            args.lrs, args, device),
        tune_and_test(
            f"Variable (N={args.channels}, global {args.pooling} pool)",
            lambda: VarResCNN(args.channels, args.pooling),
            lambda g: varres_batches(var_tr, args.batch_size, g, shuffle=True),
            lambda: varres_batches(var_va, 1000),
            lambda: varres_batches(var_te, 1000),
            args.lrs, args, device),
    ]

    print("\nNetwork                              Parameters   Best lr   Val acc   Test acc")
    for r in results:
        print(f"{r['network']:<36} {r['parameters']:>10} {r['best_lr']:>9g} "
              f"{r['validation_accuracy']:>9.4f} {r['test_accuracy']:>9.4f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "q17_final_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
