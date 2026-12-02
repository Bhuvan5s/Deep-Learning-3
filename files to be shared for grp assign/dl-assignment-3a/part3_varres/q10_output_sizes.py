"""Question 10: output sizes of a 5x5 convolution (padding 1, stride 2, 3 -> 16 channels).

Follows the report: "1024 x 768" is read as H = 1024, W = 768 (and 1920 x 1080 as H = 1920,
W = 1080). The same numbers for the usual "width x height" reading are printed as well,
so you can pick the convention you describe in the report and keep it everywhere.

Run:  python q10_output_sizes.py
"""
import torch
import torch.nn as nn


def out_size(n, k=5, s=2, p=1):
    return (n + 2 * p - k) // s + 1


def main():
    conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=2, padding=1)

    with torch.no_grad():
        for name, (H, W) in {"1024 x 768": (1024, 768), "1920 x 1080": (1920, 1080)}.items():
            expected = (1, 16, out_size(H), out_size(W))
            actual = tuple(conv(torch.zeros(1, 3, H, W)).shape)
            print(f"{name} as (H={H}, W={W}): formula {expected}, PyTorch {actual}")
            assert expected == actual

            swapped = (1, 16, out_size(W), out_size(H))
            print(f"    if the resolution is width x height (H={W}, W={H}): {swapped}")

        # eight input channels: the kernel has shape (16, 3, 5, 5) and needs exactly 3 channels
        print("\nweight shape of the convolution:", tuple(conv.weight.shape))
        try:
            conv(torch.zeros(1, 8, 1920, 1080))
            raise AssertionError("an 8-channel input should have been rejected")
        except RuntimeError as error:
            print("8-channel input is rejected:", str(error).splitlines()[0])

        # a different convolution (weights 16 x 8 x 5 x 5) accepts it
        conv8 = nn.Conv2d(8, 16, kernel_size=5, stride=2, padding=1)
        out = conv8(torch.zeros(1, 8, 1920, 1080))
        print("new convolution with 8 input channels:", tuple(conv8.weight.shape),
              "->", tuple(out.shape))
        assert tuple(out.shape) == (1, 16, out_size(1920), out_size(1080))


if __name__ == "__main__":
    main()
