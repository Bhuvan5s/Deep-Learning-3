"""Question 1: convolution with nested for loops.

The weights are one tensor Theta of shape (C_out, C_in, K_h, K_w), i.e.
C_out * C_in * K_h * K_w learnable parameters (bias ignored, as in the assignment).

The loops follow the pseudocode in the report. They are slow on purpose: this
script only shows that the pseudocode computes exactly what F.conv2d computes.

Run:  python q1_naive_conv.py
"""
# ===These 2 lines above the "import torch" line are only for the .py file to run in CPU not intended for GitHub
# For b4 sharing in GitHub, you can remove the below 2 lines which are before "import torch"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F

from utils import conv_out_size, to_pair


def naive_conv2d(X, Theta, stride=1, padding=0):
    """X: (B, C_in, H, W), Theta: (C_out, C_in, K_h, K_w) -> (B, C_out, H_out, W_out)."""
    B, C_in, H, W = X.shape
    C_out, C_in_weights, K_h, K_w = Theta.shape
    assert C_in == C_in_weights, "X and Theta must have the same number of input channels"
    S_h, S_w = to_pair(stride)
    P_h, P_w = to_pair(padding)
    H_out = conv_out_size(H, K_h, S_h, P_h)
    W_out = conv_out_size(W, K_w, S_w, P_w)

    # zero-pad P_h rows on top/bottom and P_w columns on left/right
    X_pad = F.pad(X, (P_w, P_w, P_h, P_h))
    Y = torch.zeros(B, C_out, H_out, W_out, dtype=X.dtype, device=X.device)

    for b in range(B):
        for o in range(C_out):
            for i in range(H_out):
                for j in range(W_out):
                    total = 0.0
                    for c in range(C_in):
                        for r in range(K_h):
                            for s in range(K_w):
                                row = i * S_h + r
                                col = j * S_w + s
                                total = total + X_pad[b, c, row, col] * Theta[o, c, r, s]
                    Y[b, o, i, j] = total
    return Y


def main():
    torch.manual_seed(0)
    # (input shape, C_out, kernel, stride, padding)
    cases = [
        ((2, 3, 8, 8), 4, (3, 3), 1, 1),
        ((2, 3, 8, 8), 4, (3, 3), 2, 0),
        ((2, 3, 8, 8), 4, (3, 3), 2, 1),
        ((1, 2, 7, 9), 3, (3, 5), (2, 1), (1, 2)),   # rectangular kernel, different S and P
    ]
    for shape, C_out, (K_h, K_w), stride, padding in cases:
        X = torch.randn(*shape, dtype=torch.double)
        Theta = torch.randn(C_out, shape[1], K_h, K_w, dtype=torch.double)

        mine = naive_conv2d(X, Theta, stride, padding)
        ref = F.conv2d(X, Theta, stride=stride, padding=padding)

        same_shape = mine.shape == ref.shape
        max_diff = (mine - ref).abs().max().item()
        print(f"input={shape} kernel={(K_h, K_w)} stride={stride} padding={padding}: "
              f"output {tuple(mine.shape)}, max |difference| = {max_diff:.2e}")
        assert same_shape and torch.allclose(mine, ref)

    n_params = 4 * 3 * 3 * 3
    print(f"\nparameters of a layer with 3 -> 4 channels and a 3x3 kernel: {n_params}")


if __name__ == "__main__":
    main()
