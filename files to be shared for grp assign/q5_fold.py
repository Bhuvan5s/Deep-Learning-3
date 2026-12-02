"""Question 5: backward pass of the convolution with respect to the INPUT.

Forward (Question 4):   U = unfold(X) -> A (N, K) -> Z = A W (N, C_out) -> Y
Backward, in reverse order, given G_Y = dL/dY of shape (B, C_out, H_out, W_out):
  (i)   G_Z = permute/reshape of G_Y               (N, C_out)
  (ii)  G_A = G_Z W^T                              (N, K)
  (iii) G_U = reshape/permute of G_A               (B, K, P)
  (iv)  G_X = fold(G_U)  (sum of all copies of a pixel, padding discarded)

Run:  python q5_fold.py
"""
# ===These 2 lines above the "import torch" line are only for the .py file to run in CPU not intended for GitHub
# For b4 sharing in GitHub, you can remove the below 2 lines which are before "import torch"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F

from utils import conv_out_size, to_pair


def naive_fold(U, output_size, kernel_size, stride=1, padding=0):
    """Adjoint of unfold: every entry of U is added back onto the input pixel
    it was copied from. Entries that fall on the zero padding are discarded."""
    H, W = output_size
    Kh, Kw = to_pair(kernel_size)
    Sh, Sw = to_pair(stride)
    Ph, Pw = to_pair(padding)
    B, K, P = U.shape
    C = K // (Kh * Kw)
    H_out = conv_out_size(H, Kh, Sh, Ph)
    W_out = conv_out_size(W, Kw, Sw, Pw)

    X_pad = torch.zeros(B, C, H + 2 * Ph, W + 2 * Pw, dtype=U.dtype, device=U.device)
    for b in range(B):
        for i in range(H_out):
            for j in range(W_out):
                p = i * W_out + j
                for c in range(C):
                    for r in range(Kh):
                        for s in range(Kw):
                            k = c * Kh * Kw + r * Kw + s
                            X_pad[b, c, i * Sh + r, j * Sw + s] += U[b, k, p]
    return X_pad[:, :, Ph:Ph + H, Pw:Pw + W]   # remove the padding


def conv_input_gradient(grad_output, kernel, input_size, kernel_size,
                        stride=1, padding=0, fold_fn=naive_fold):
    """dL/dX for a convolution whose kernel is stored as W of shape (K, C_out)."""
    B, O, H_out, W_out = grad_output.shape
    K = kernel.shape[0]
    G_Z = grad_output.permute(0, 2, 3, 1).reshape(B * H_out * W_out, O)   # (N, O)
    G_A = G_Z @ kernel.t()                                                # (N, K)
    G_U = G_A.reshape(B, H_out * W_out, K).transpose(1, 2).contiguous()   # (B, K, P)
    return fold_fn(G_U, input_size, kernel_size, stride, padding)


def forward(x, kernel, kernel_size, stride, padding):
    """Reference forward pass built from F.unfold, so autograd can be used."""
    B = x.shape[0]
    Kh, Kw = to_pair(kernel_size)
    Sh, Sw = to_pair(stride)
    Ph, Pw = to_pair(padding)
    H_out = conv_out_size(x.shape[2], Kh, Sh, Ph)
    W_out = conv_out_size(x.shape[3], Kw, Sw, Pw)
    U = F.unfold(x, (Kh, Kw), padding=(Ph, Pw), stride=(Sh, Sw))          # (B, K, P)
    A = U.transpose(1, 2).reshape(B * H_out * W_out, -1)                  # (N, K)
    Z = A @ kernel                                                        # (N, O)
    return Z.reshape(B, H_out, W_out, -1).permute(0, 3, 1, 2)


def main():
    torch.manual_seed(0)

    # 1) naive fold == F.fold
    U = torch.randn(2, 27, 16, dtype=torch.double)
    mine = naive_fold(U, (7, 7), (3, 3), stride=2, padding=1)
    ref = F.fold(U, output_size=(7, 7), kernel_size=(3, 3), padding=1, stride=2)
    print("naive_fold == F.fold:", torch.allclose(mine, ref))
    assert torch.allclose(mine, ref)

    # 2) input gradient == autograd (stride 2, padding 1: overlapping and
    #    partly padded patches; rectangular kernel and input)
    for (ks, stride, padding, size) in [((3, 3), 2, 1, (7, 7)),
                                        ((3, 2), 1, 1, (6, 5)),
                                        ((2, 4), 2, 2, (7, 9))]:
        C, O = 3, 4
        x = torch.randn(2, C, *size, dtype=torch.double, requires_grad=True)
        W = torch.randn(C * ks[0] * ks[1], O, dtype=torch.double)
        y = forward(x, W, ks, stride, padding)
        G = torch.randn_like(y)
        (y * G).sum().backward()
        manual = conv_input_gradient(G, W, size, ks, stride, padding)
        ok = torch.allclose(manual, x.grad)
        print(f"kernel={ks} stride={stride} padding={padding}: "
              f"matches autograd: {ok}")
        assert ok


if __name__ == "__main__":
    main()
