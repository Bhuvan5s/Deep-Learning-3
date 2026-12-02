"""Question 9: effect of data augmentation on the baseline CNN (Question 8).

Augmentation (training set only, drawn anew every epoch because it is part of the
dataset transform that the DataLoader applies on every pass):
    RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))   before ToTensor
The test set serves as validation set (allowed by the assignment), so all 60 000
training images are used for training. Both runs use the same seed, lr 1e-3,
batch size 16 and 10 epochs.

Run:   python q9_augmentation.py
Smoke: python q9_augmentation.py --smoke      # tiny fake data, only checks the code path
"""
import argparse
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from data import DEFAULT_DATA_DIR, RESULTS_DIR
from model import BaselineCNN


def make_datasets(augment, smoke, data_dir):
    plain = transforms.ToTensor()
    augmented = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
    ])
    train_transform = augmented if augment else plain
    if smoke:   # random 1x28x28 images, only to test the pipeline
        train = datasets.FakeData(256, (1, 28, 28), 10, transform=train_transform)
        test = datasets.FakeData(128, (1, 28, 28), 10, transform=plain, random_offset=1)
    else:
        train = datasets.MNIST(str(data_dir), train=True, download=True, transform=train_transform)
        test = datasets.MNIST(str(data_dir), train=False, download=True, transform=plain)  # never augmented
    return train, test


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def run(augment, epochs, lr, batch_size, seed, smoke, data_dir):
    torch.manual_seed(seed)                       # same initialisation for both runs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, test_set = make_datasets(augment, smoke, data_dir)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=generator, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=0)

    model = BaselineCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    accuracies = []
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:       # new random transforms every epoch
            images, labels = images.to(device), labels.to(device)
            loss = F.cross_entropy(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        acc = evaluate(model, test_loader, device)
        accuracies.append(acc)
        print(f"  [{'aug ' if augment else 'base'}] epoch {epoch:2d}  test acc {acc:.4f}")
    return accuracies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 2

    results = {}
    for name, augment in [("baseline", False), ("augmented", True)]:
        print(f"Training {name} model ...")
        results[name] = run(augment, args.epochs, args.lr, args.batch_size,
                            args.seed, args.smoke, args.data_dir)

    print("\nModel        final acc   min-max over epochs")
    for name, accs in results.items():
        print(f"{name:<12} {accs[-1]:.4f}      {min(accs):.4f} - {max(accs):.4f}")

    if not args.smoke:
        RESULTS_DIR.mkdir(exist_ok=True)
        with open(RESULTS_DIR / "q9_results.json", "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
