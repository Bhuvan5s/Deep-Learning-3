"""Question 2: output size of a convolution.

For one spatial dimension with input size n, kernel k, stride s and padding p:

    out = floor((n + 2p - k) / s) + 1

Run:  python q2_output_shape.py
"""
# ===These 2 lines above the "import torch" line are only for the .py file to run in CPU not intended for GitHub
# For b4 sharing in GitHub, you can remove the below 2 lines which are before "import torch"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
import torch
import torch.nn.functional as F


def conv_output_shape(input_shape, out_channels, kernel_size, stride=(1, 1), padding=(0, 0)):
    """Predicted output shape (B, C_out, H_out, W_out) for a convolution without dilation.

    kernel_size, stride and padding are (height, width) pairs.
    Python's // is the floor operation.
    """
    B, C_in, H, W = input_shape
    K_h, K_w = kernel_size
    S_h, S_w = stride
    P_h, P_w = padding

    H_out = (H + 2 * P_h - K_h) // S_h + 1
    W_out = (W + 2 * P_w - K_w) // S_w + 1
    return (B, out_channels, H_out, W_out)


def check_against_pytorch():
    # input shape, output channels, kernel, stride, padding
    cases = [
        ((2, 3, 7, 7), 4, (3, 3), (2, 2), (1, 1)),
        ((2, 3, 5, 5), 4, (3, 3), (1, 1), (0, 0)),
        ((2, 3, 6, 6), 4, (3, 3), (2, 2), (0, 0)),
        ((2, 3, 7, 9), 4, (3, 3), (2, 2), (1, 1)),
        ((1, 1, 8, 10), 6, (3, 5), (2, 1), (1, 2)),
    ]
    for shape, C_out, kernel, stride, padding in cases:
        B, C_in, H, W = shape
        X = torch.randn(B, C_in, H, W)
        Theta = torch.randn(C_out, C_in, *kernel)

        predicted = conv_output_shape(shape, C_out, kernel, stride, padding)
        actual = tuple(F.conv2d(X, Theta, stride=stride, padding=padding).shape)
        print("Predicted:", predicted, "Actual:", actual)
        assert predicted == actual

    # worked example of the report: (2, 3, 7, 7), 3x3 kernel, stride 2, padding 1
    assert conv_output_shape((2, 3, 7, 7), 4, (3, 3), (2, 2), (1, 1)) == (2, 4, 4, 4)
    print("worked example (2, 3, 7, 7) -> (2, 4, 4, 4): OK")


def check_random_combinations(n_trials=200, seed=0):
    rng = random.Random(seed)
    for _ in range(n_trials):
        K_h, K_w = rng.randint(1, 5), rng.randint(1, 5)
        S_h, S_w = rng.randint(1, 3), rng.randint(1, 3)
        P_h, P_w = rng.randint(0, 3), rng.randint(0, 3)
        # the padded input must be at least as large as the kernel
        H = rng.randint(max(1, K_h - 2 * P_h), 30)
        W = rng.randint(max(1, K_w - 2 * P_w), 30)
        C_in, C_out, B = rng.randint(1, 3), rng.randint(1, 4), rng.randint(1, 2)

        predicted = conv_output_shape((B, C_in, H, W), C_out, (K_h, K_w), (S_h, S_w), (P_h, P_w))
        X = torch.zeros(B, C_in, H, W)
        Theta = torch.zeros(C_out, C_in, K_h, K_w)
        actual = tuple(F.conv2d(X, Theta, stride=(S_h, S_w), padding=(P_h, P_w)).shape)
        assert predicted == actual, (predicted, actual)
    print(f"formula matched F.conv2d on {n_trials} random combinations")


if __name__ == "__main__":
    torch.manual_seed(0)
    check_against_pytorch()
    check_random_combinations()
