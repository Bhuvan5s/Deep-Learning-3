"""Question 7: load MNIST into tensors, split 50 000 / 10 000, loop over batches of 16.

Checks the shapes and dtypes stated in the report, the split, and that one
epoch has 3 125 batches without an incomplete one.

Run:  python q7_data_loop.py [--data-dir ../data]
"""
import argparse

import torch

from data import DEFAULT_DATA_DIR, load_mnist_tensors, training_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_tensors(
        args.data_dir, split_seed=args.split_seed)

    print("X_train", tuple(X_train.shape), X_train.dtype, " y_train", tuple(y_train.shape), y_train.dtype)
    print("X_val  ", tuple(X_val.shape), X_val.dtype, " y_val  ", tuple(y_val.shape))
    print("X_test ", tuple(X_test.shape), X_test.dtype, " y_test ", tuple(y_test.shape))
    print(f"pixel range: {X_train.min().item():.1f} - {X_train.max().item():.1f}")

    assert X_train.shape == (50000, 1, 28, 28) and y_train.shape == (50000,)
    assert X_val.shape == (10000, 1, 28, 28) and y_val.shape == (10000,)
    assert X_test.shape == (10000, 1, 28, 28) and y_test.shape == (10000,)
    assert X_train.dtype == torch.float32 and y_train.dtype == torch.int64

    # one epoch of the training loop (no model yet: Question 8 adds it)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(args.seed)
    n_batches, n_seen = 0, 0
    for images, labels in training_batches(X_train, y_train, args.batch_size, generator):
        images, labels = images.to(device), labels.to(device)   # only the current batch moves
        if n_batches == 0:
            print("first batch:", tuple(images.shape), tuple(labels.shape))
            assert images.shape == (args.batch_size, 1, 28, 28)
        n_batches += 1
        n_seen += len(labels)

    print(f"batches per epoch: {n_batches}, examples seen: {n_seen}")
    assert n_seen == 50000
    if 50000 % args.batch_size == 0:
        assert n_batches == 50000 // args.batch_size       # 3125 for batch size 16

    # a second epoch uses a different order, but the whole run is reproducible
    first_epoch = next(training_batches(X_train, y_train, args.batch_size,
                                        torch.Generator().manual_seed(args.seed)))[1]
    again = next(training_batches(X_train, y_train, args.batch_size,
                                  torch.Generator().manual_seed(args.seed)))[1]
    assert torch.equal(first_epoch, again)
    print("same seed -> same batch order: True")


if __name__ == "__main__":
    main()
