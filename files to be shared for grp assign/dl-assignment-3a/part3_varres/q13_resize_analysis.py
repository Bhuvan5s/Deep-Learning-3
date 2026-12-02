"""Question 13 (discussion question): numbers that support the downsides of resizing to 64x64.

For every native resolution this prints
  * the share of background (almost black) pixels,
  * the height of the digit (bounding box) in the original image,
  * the height the digit would have after resizing the image to 64x64.

If the digit has the same pixel size at every resolution and only the black border grows,
then resizing everything to 64x64 shows the same digit at different scales, and large
parts of the 64x64 input are empty background.

Run:  python q13_resize_analysis.py
"""
import argparse


from data import DEFAULT_DATA_DIR, load_split, get_split_dirs


def digit_height(X, threshold=25):
    """Bounding-box height of the digit in each image of X (n, 1, r, r) uint8."""
    mask = X[:, 0] > threshold                          # (n, r, r) foreground pixels
    rows = mask.any(dim=2)                              # (n, r) rows containing foreground
    has_digit = rows.any(dim=1)
    r = rows.shape[1]
    first = rows.float().argmax(dim=1)
    last = r - 1 - rows.flip(1).float().argmax(dim=1)
    return (last - first + 1)[has_digit].float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--target", type=int, default=64, help="resolution everything would be resized to")
    args = parser.parse_args()

    train_dir, _ = get_split_dirs(args.data_dir)
    raw = load_split(train_dir, cache_path=f"{args.data_dir}/cache_varres_train.pt")

    print(f"{'resolution':>10} {'images':>8} {'background %':>13} {'digit height':>13} "
          f"{'after resize to ' + str(args.target):>20}")
    for r, X in raw["native"].items():
        background = (X <= 25).float().mean().item() * 100
        height = digit_height(X).mean().item()
        scaled = height * args.target / r
        print(f"{r:>10} {len(X):>8} {background:>12.1f}% {height:>12.1f}px {scaled:>18.1f}px")

    print("\nIf 'digit height' is about the same for all resolutions, resizing to "
          f"{args.target}x{args.target} magnifies the digit by a different factor per resolution.")


if __name__ == "__main__":
    main()
