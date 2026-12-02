"""Question 16: global max pooling versus global mean pooling.

Trains VarResCNN (N = 81) with both poolings for several seeds on the same 90/10
train/validation split and reports the VALIDATION accuracy (test set not used).
For every run both the accuracy after the last epoch and the best epoch are listed.

Run:   python q16_pooling_comparison.py
       python q16_pooling_comparison.py --epochs 8 --seeds 0 1 2
Quick: python q16_pooling_comparison.py --limit 2000 --epochs 2 --seeds 0
"""
import argparse
import csv
import statistics

from data import (DEFAULT_DATA_DIR, RESULTS_DIR, load_dataset, select_subset,
                  train_val_indices)
from engine import fit, get_device, set_seed, varres_batches
from model import VarResCNN, count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--channels", type=int, default=81)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = get_device()
    print("device:", device)
    train_raw, _ = load_dataset(args.data_dir)
    train_idx, val_idx = train_val_indices(len(train_raw["y"]), 0.1, args.split_seed)
    if args.limit:
        train_idx, val_idx = train_idx[:args.limit], val_idx[:args.limit]
    _, train_data = select_subset(train_raw, train_idx)
    _, val_data = select_subset(train_raw, val_idx)

    results = {"max": [], "mean": []}      # pooling -> list of (final accuracy, best accuracy)
    for pooling in ("max", "mean"):
        for seed in args.seeds:
            print(f"\n== global {pooling} pooling, seed {seed} ==")
            set_seed(seed)
            model = VarResCNN(args.channels, pooling).to(device)
            if seed == args.seeds[0] and pooling == "max":
                print("parameters:", count_parameters(model))
            history, _, best_epoch = fit(
                model,
                train_batches_fn=lambda g: varres_batches(train_data, args.batch_size, g, shuffle=True),
                val_batches_fn=lambda: varres_batches(val_data, 1000),
                epochs=args.epochs, lr=args.lr, device=device, seed=seed)
            results[pooling].append((history[-1]["val_acc"], history[best_epoch - 1]["val_acc"]))

    def mean_std(values):
        return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)

    print("\nValidation accuracy after the last epoch (best epoch in brackets)")
    header = "".join(f"{'seed ' + str(s):>18}" for s in args.seeds)
    print(f"{'pooling':<8}{header}{'mean +- std':>20}")
    rows = []
    for pooling, runs in results.items():
        cells = "".join(f"{final:>10.4f} ({best:.4f})" for final, best in runs)
        mean, std = mean_std([final for final, _ in runs])
        print(f"{pooling:<8}{cells}{mean:>12.4f} +- {std:.4f}")
        rows.append([pooling] + [f"{final:.4f}" for final, _ in runs] + [f"{mean:.4f}", f"{std:.4f}"])

    winner = max(results, key=lambda p: statistics.mean(f for f, _ in results[p]))
    print(f"\nhigher mean validation accuracy: global {winner} pooling")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "q16_pooling_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pooling"] + [f"seed_{s}" for s in args.seeds] + ["mean", "std"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
