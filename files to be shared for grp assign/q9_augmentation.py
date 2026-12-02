"""Question 9: effect of data augmentation on the baseline CNN (Question 8).

Augmentation (training set only, drawn anew every epoch because it lives in the
dataset transform):  RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))
applied BEFORE ToTensor. The test set is used as validation set (allowed by the
assignment), so the full 60 000-image training set is used for training.
Both runs use the same seed, lr = 1e-3, batch size 16 and 10 epochs.

Run:   python q9_augmentation.py                # full experiment
Smoke: python q9_augmentation.py --smoke        # tiny fake data, checks the code path only
"""
# ===These 2 lines above the "import torch" line are only for the .py file to run in CPU not intended for GitHub
# For b4 sharing in GitHub, you can remove the below 2 lines which are before "import torch"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import BaselineCNN


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_datasets(augment, smoke):
    plain = transforms.ToTensor()
    augmented = transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
    ])
    train_tf = augmented if augment else plain
    if smoke:  # random 1x28x28 images, only to test the pipeline
        train = datasets.FakeData(256, (1, 28, 28), 10, transform=train_tf)
        test = datasets.FakeData(128, (1, 28, 28), 10, transform=plain, random_offset=1)
    else:
        train = datasets.MNIST("./data", train=True, download=True, transform=train_tf)
        test = datasets.MNIST("./data", train=False, download=True, transform=plain)
    return train, test


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def run(augment, epochs, lr, batch_size, seed, smoke):
    torch.manual_seed(seed)                      # same init / augmentation RNG stream start
    device = get_device()
    train_set, test_set = make_datasets(augment, smoke)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=generator, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=0)

    model = BaselineCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    accuracies = []
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:      # new random transforms each epoch
            images, labels = images.to(device), labels.to(device)
            loss = F.cross_entropy(model(images), labels)   # logits, no explicit softmax
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        acc = evaluate(model, test_loader, device)
        accuracies.append(acc)
        print(f"  [{'aug ' if augment else 'base'}] epoch {epoch:2d}  test acc {acc:.4f}")
    return accuracies


def main():
    parser = argparse.ArgumentParser()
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
                            args.seed, args.smoke)

    print("\nModel        final acc   min-max over epochs")
    for name, accs in results.items():
        print(f"{name:<12} {accs[-1]:.4f}      {min(accs):.4f} - {max(accs):.4f}")

    if not args.smoke:
        with open("results_q9.json", "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
