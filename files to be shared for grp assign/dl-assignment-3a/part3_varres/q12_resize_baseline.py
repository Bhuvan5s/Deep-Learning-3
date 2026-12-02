"""Question 12: mnist-varres through the network of Question 8, after resizing to 28x28.

Images are loaded with ImageFolder, converted to one channel (Grayscale(1)), resized to
28x28 (Resize BEFORE ToTensor), and 10% of the training data is held out for validation.
The epoch with the best validation accuracy is evaluated once on the test set.

Run:   python q12_resize_baseline.py
       python q12_resize_baseline.py --epochs 8 --lr 1e-3
Quick: python q12_resize_baseline.py --limit 2000 --epochs 2
"""
import argparse
import csv

import torch

from data import RESULTS_DIR, DEFAULT_DATA_DIR, load_dataset, select_subset, train_val_indices
from engine import evaluate, fit, fixed_batches, get_device, set_seed
from model import FixedResCNN, count_parameters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None,
                        help="use only this many images per split (quick test)")
    args = parser.parse_args()

    device = get_device()
    print("device:", device)
    train_raw, test_raw = load_dataset(args.data_dir)

    train_idx, val_idx = train_val_indices(len(train_raw["y"]), 0.1, args.split_seed)
    test_idx = torch.arange(len(test_raw["y"]))
    if args.limit:
        train_idx, val_idx, test_idx = train_idx[:args.limit], val_idx[:args.limit], test_idx[:args.limit]

    (X_train, y_train), _ = select_subset(train_raw, train_idx)
    (X_val, y_val), _ = select_subset(train_raw, val_idx)
    (X_test, y_test), _ = select_subset(test_raw, test_idx)
    print(f"train {tuple(X_train.shape)}, validation {tuple(X_val.shape)}, test {tuple(X_test.shape)}")

    set_seed(args.seed)
    model = FixedResCNN().to(device)
    print("parameters:", count_parameters(model))

    history, best_state, best_epoch = fit(
        model,
        train_batches_fn=lambda g: fixed_batches(X_train, y_train, args.batch_size, g, shuffle=True),
        val_batches_fn=lambda: fixed_batches(X_val, y_val, 1000),
        epochs=args.epochs, lr=args.lr, device=device, seed=args.seed)

    model.load_state_dict(best_state)
    test_loss, test_acc, correct, total = evaluate(model, fixed_batches(X_test, y_test, 1000), device)
    best_val = history[best_epoch - 1]["val_acc"]
    print(f"\nbest epoch {best_epoch}: validation accuracy {best_val:.4f}")
    print(f"test accuracy {test_acc:.4f} ({correct}/{total}), test loss {test_loss:.4f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"q12_resize28_seed{args.seed}_epochs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


if __name__ == "__main__":
    main()
