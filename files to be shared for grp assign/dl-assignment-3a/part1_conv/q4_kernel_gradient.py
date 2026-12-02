"""Question 4: gradient of the loss with respect to the convolution kernel.

Forward pass (notation of the report):
    U = unfold(X)                          (B, K, P),  K = C_in*K_h*K_w,  P = H_out*W_out
    A = U reordered to (B, P, K) -> (N, K) with N = B*P (one patch per row)
    W = Theta.reshape(C_out, K).T          (K, C_out)
    Z = A W                                (N, C_out)
    Y = Z.reshape(B, H_out, W_out, C_out).permute(0, 3, 1, 2)

Backward with respect to the kernel:
    G_Z = G_Y.permute(0, 2, 3, 1).reshape(N, C_out)
    dL/dW     = A^T G_Z                    (K, C_out)
    dL/dTheta = (A^T G_Z)^T reshaped to (C_out, C_in, K_h, K_w)

The script checks the forward pass against F.conv2d and the gradient against
(1) autograd on F.conv2d and (2) the explicit index sum of the report.

Run:  python q4_kernel_gradient.py
"""
# ===These 2 lines above the "import torch" line are only for the .py file to run in CPU not intended for GitHub
# For b4 sharing in GitHub, you can remove the below 2 lines which are before "import torch"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import itertools
import torch
import torch.nn.functional as F

from utils import conv_out_size, to_pair


def patch_matrix(X, kernel_size, stride, padding):
    """A with shape (N, K): one flattened patch per row, ordered image by image, row-major."""
    U = F.unfold(X, kernel_size, padding=padding, stride=stride)      # (B, K, P)
    return U.transpose(1, 2).reshape(-1, U.shape[1])                  # (B*P, K)


def forward_via_matmul(X, Theta, stride, padding):
    B = X.shape[0]
    C_out, C_in, K_h, K_w = Theta.shape
    S_h, S_w = to_pair(stride)
    P_h, P_w = to_pair(padding)
    H_out = conv_out_size(X.shape[2], K_h, S_h, P_h)
    W_out = conv_out_size(X.shape[3], K_w, S_w, P_w)

    A = patch_matrix(X, (K_h, K_w), (S_h, S_w), (P_h, P_w))           # (N, K)
    W = Theta.reshape(C_out, -1).t()                                  # (K, C_out)
    Z = A @ W                                                         # (N, C_out)
    Y = Z.reshape(B, H_out, W_out, C_out).permute(0, 3, 1, 2)
    return Y, A


def kernel_gradient(G_Y, A, kernel_shape):
    """dL/dTheta from the upstream gradient G_Y and the patch matrix A."""
    C_out = G_Y.shape[1]
    G_Z = G_Y.permute(0, 2, 3, 1).reshape(-1, C_out)                  # (N, C_out)
    G_W = A.t() @ G_Z                                                 # (K, C_out)
    return G_W.t().reshape(kernel_shape)                              # (C_out, C_in, K_h, K_w)


def kernel_gradient_loops(G_Y, X, kernel_shape, stride, padding):
    """Scalar formula: dL/dTheta[o,c,r,s] = sum_{b,i,j} G_Y[b,o,i,j] * X_pad[b,c,i*S_h+r,j*S_w+s]."""
    B, _, H_out, W_out = G_Y.shape
    C_out, C_in, K_h, K_w = kernel_shape
    S_h, S_w = to_pair(stride)
    P_h, P_w = to_pair(padding)
    X_pad = F.pad(X, (P_w, P_w, P_h, P_h))
    grad = torch.zeros(kernel_shape, dtype=X.dtype)
    for o, c, r, s in itertools.product(range(C_out), range(C_in), range(K_h), range(K_w)):
        total = 0.0
        for b in range(B):
            for i in range(H_out):
                for j in range(W_out):
                    total = total + G_Y[b, o, i, j] * X_pad[b, c, i * S_h + r, j * S_w + s]
        grad[o, c, r, s] = total
    return grad


def main():
    torch.manual_seed(0)
    # (input shape, C_out, kernel, stride, padding)
    cases = [
        ((2, 3, 6, 6), 4, (3, 3), 1, 1),                 # square kernel
        ((2, 2, 7, 5), 3, (3, 2), (2, 1), (1, 0)),       # rectangular kernel, different S and P
    ]
    for shape, C_out, kernel, stride, padding in cases:
        X = torch.randn(*shape, dtype=torch.double)
        Theta = torch.randn(C_out, shape[1], *kernel, dtype=torch.double, requires_grad=True)

        # forward pass: matrix multiplication vs F.conv2d
        Y, A = forward_via_matmul(X, Theta.detach(), stride, padding)
        Y_ref = F.conv2d(X, Theta, stride=stride, padding=padding)
        fwd_diff = (Y - Y_ref).abs().max().item()

        # backward pass: A^T G_Z vs autograd vs explicit sum
        G_Y = torch.randn_like(Y_ref)
        (Y_ref * G_Y).sum().backward()
        mine = kernel_gradient(G_Y, A, Theta.shape)
        loops = kernel_gradient_loops(G_Y, X, tuple(Theta.shape), stride, padding)

        print(f"input={shape} kernel={kernel} stride={stride} padding={padding}")
        print(f"  forward  max |diff| = {fwd_diff:.2e}")
        print(f"  gradient max |diff| vs autograd = {(mine - Theta.grad).abs().max().item():.2e}, "
              f"vs index sum = {(mine - loops).abs().max().item():.2e}")
        assert fwd_diff < 1e-10
        assert torch.allclose(mine, Theta.grad) and torch.allclose(mine, loops)
        assert mine.shape == Theta.shape


if __name__ == "__main__":
    main()
