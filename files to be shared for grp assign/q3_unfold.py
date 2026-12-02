"""Question 3: naive implementation of unfold (im2col) with explicit loops.

Output shape (B, K, P) with K = C_in*K_h*K_w and P = H_out*W_out.
Patches are numbered row-major, p = i*W_out + j, and each patch is flattened
channel-first, k = c*K_h*K_w + r*K_w + s (the ordering used by F.unfold).

Run:  python q3_unfold.py
"""
# ===These 2 lines above the "import torch" line are only for the .py file to run in CPU not intended for GitHub
# For b4 sharing in GitHub, you can remove the below 2 lines which are before "import torch"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F

from utils import conv_out_size, to_pair


def naive_unfold(x, kernel_size, stride=1, padding=0):
    B, C, H, W = x.shape
    Kh, Kw = to_pair(kernel_size)
    Sh, Sw = to_pair(stride)
    Ph, Pw = to_pair(padding)
    H_out = conv_out_size(H, Kh, Sh, Ph)
    W_out = conv_out_size(W, Kw, Sw, Pw)

    # pad Ph rows top/bottom and Pw columns left/right
    x_pad = F.pad(x, (Pw, Pw, Ph, Ph))
    U = torch.zeros(B, C * Kh * Kw, H_out * W_out, dtype=x.dtype, device=x.device)

    for b in range(B):
        for i in range(H_out):
            for j in range(W_out):
                p = i * W_out + j                      # patch index
                for c in range(C):
                    for r in range(Kh):
                        for s in range(Kw):
                            k = c * Kh * Kw + r * Kw + s   # position inside patch
                            U[b, k, p] = x_pad[b, c, i * Sh + r, j * Sw + s]
    return U


def main():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 7, 7)
    cases = [  # (kernel_size, stride, padding)
        ((3, 3), 1, 1),
        ((3, 3), 2, 0),
        ((2, 4), 1, 2),
    ]
    for kernel_size, stride, padding in cases:
        mine = naive_unfold(x, kernel_size, stride, padding)
        ref = F.unfold(x, kernel_size, padding=padding, stride=stride)
        same = torch.equal(mine, ref)
        print(f"kernel={kernel_size} stride={stride} padding={padding}: "
              f"shape={tuple(mine.shape)} identical to F.unfold: {same}")
        assert same


if __name__ == "__main__":
    main()
