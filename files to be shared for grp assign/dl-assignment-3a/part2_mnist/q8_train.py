"""Question 8: baseline CNN on MNIST.

Settings of the report: Adam, lr 0.001, batch size 16, 5 epochs, experiment seed 123,
split seed 42. Training examples are reshuffled every epoch. The checkpoint with the
highest VALIDATION accuracy is kept; only that checkpoint is evaluated on the test set.

Writes (in <repo>/results/):
    q8_baseline_seed<seed>_epochs.csv     metrics per epoch
    q8_baseline_seed<seed>_best_test.csv  test result of the selected checkpoint
    q8_baseline_seed<seed>_best.pt        weights of the selected checkpoint

Run:  python q8_train.py
      python q8_train.py --lr 3e-4 --epochs 8 --seed 1
"""
import argparse
import csv

import torch
import torch.nn.functional as F

from data import DEFAULT_DATA_DIR, RESULTS_DIR, load_mnist_tensors, training_batches
from model import BaselineCNN, count_parameters


@torch.no_grad()
def evaluate(model, X, y, device, batch_size=1000):
    """Return (mean loss per example, accuracy, number of correct predictions)."""
    model.eval()
    loss_sum, correct = 0.0, 0
    for start in range(0, len(X), batch_size):
        xb = X[start:start + batch_size].to(device)
        yb = y[start:start + batch_size].to(device)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(dim=1) == yb).sum().item()
    return loss_sum / len(X), correct / len(X), correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    torch.manual_seed(args.seed)
    batch_generator = torch.Generator().manual_seed(args.seed)

    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_tensors(
        args.data_dir, split_seed=args.split_seed)

    model = BaselineCNN().to(device)
    print("parameters:", count_parameters(model))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"q8_baseline_seed{args.seed}"
    checkpoint_path = RESULTS_DIR / f"{tag}_best.pt"

    rows, best_val_acc, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct = 0.0, 0
        for xb, yb in training_batches(X_train, y_train, args.batch_size, batch_generator):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)               # logits in, no explicit softmax
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(dim=1) == yb).sum().item()

        train_loss, train_acc = loss_sum / len(X_train), correct / len(X_train)
        val_loss, val_acc, _ = evaluate(model, X_val, y_val, device)
        print(f"epoch {epoch}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")
        rows.append({
            "epoch": epoch, "seed": args.seed, "split_seed": args.split_seed,
            "learning_rate": args.lr, "batch_size": args.batch_size,
            "training_loss": train_loss, "training_accuracy": round(train_acc, 5),
            "validation_loss": val_loss, "validation_accuracy": round(val_acc, 4),
        })
        if val_acc > best_val_acc:                            # selection uses validation only
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), checkpoint_path)

    with open(RESULTS_DIR / f"{tag}_epochs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # evaluate the selected checkpoint once on the test set
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_acc, n_correct = evaluate(model, X_test, y_test, device)
    print(f"best epoch {best_epoch} (val acc {best_val_acc:.4f}) -> "
          f"test loss {test_loss:.4f}, test acc {test_acc:.4f} "
          f"({n_correct} correct, {len(X_test) - n_correct} errors)")

    with open(RESULTS_DIR / f"{tag}_best_test.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["checkpoint", "epoch", "validation_accuracy", "test_loss",
                         "test_accuracy", "correct", "total"])
        writer.writerow([f"results/{checkpoint_path.name}", best_epoch, round(best_val_acc, 4),
                         test_loss, round(test_acc, 4), n_correct, len(X_test)])


if __name__ == "__main__":
    main()
