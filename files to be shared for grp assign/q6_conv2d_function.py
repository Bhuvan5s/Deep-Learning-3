"""Question 6: convolution as a custom torch.autograd.Function.

The kernel is stored as a matrix W of shape (K, C_out), K = C_in*K_h*K_w.
Its size cannot be recovered from W, so kernel_size is passed explicitly.
Bias is omitted, as in the assignment.

Forward : U = unfold(X); A = U^T reshaped to (N, K); Z = A W; Y = reshape(Z)
Backward: G_Z from G_Y; dL/dW = A^T G_Z (Question 4); dL/dX = fold(G_Z W^T) (Question 5)

Run:  python q6_conv2d_function.py
"""

# ===These 2 lines above the "import torch" line are only for the .py file to run in CPU not intended for GitHub
# For b4 sharing in GitHub, you can remove the below 2 lines which are before "import torch"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

 
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import conv_out_size, to_pair


class Conv2DFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_batch, kernel, kernel_size=(3, 3), stride=1, padding=1):
        kernel_size, stride, padding = to_pair(kernel_size), to_pair(stride), to_pair(padding)
        # save both tensors in ONE call: a second save_for_backward call
        # overwrites the first one
        ctx.save_for_backward(input_batch, kernel)
        ctx.kernel_size, ctx.stride, ctx.padding = kernel_size, stride, padding

        B, _, H, W = input_batch.shape
        H_out = conv_out_size(H, kernel_size[0], stride[0], padding[0])
        W_out = conv_out_size(W, kernel_size[1], stride[1], padding[1])

        U = F.unfold(input_batch, kernel_size, padding=padding, stride=stride)  # (B, K, P)
        A = U.transpose(1, 2).reshape(B * H_out * W_out, -1)                    # (N, K)
        Z = A @ kernel                                                          # (N, C_out)
        return Z.reshape(B, H_out, W_out, -1).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def backward(ctx, grad_output):
        x, kernel = ctx.saved_tensors
        kernel_size, stride, padding = ctx.kernel_size, ctx.stride, ctx.padding
        B, O, H_out, W_out = grad_output.shape

        G_Z = grad_output.permute(0, 2, 3, 1).reshape(B * H_out * W_out, O)     # (N, C_out)

        grad_x = grad_kernel = None
        if ctx.needs_input_grad[0]:
            G_A = G_Z @ kernel.t()                                              # (N, K)
            G_U = G_A.reshape(B, H_out * W_out, -1).transpose(1, 2).contiguous()  # (B, K, P)
            grad_x = F.fold(G_U, output_size=tuple(x.shape[2:]),
                            kernel_size=kernel_size, padding=padding, stride=stride)
        if ctx.needs_input_grad[1]:
            U = F.unfold(x, kernel_size, padding=padding, stride=stride)        # (B, K, P)
            A = U.transpose(1, 2).reshape(B * H_out * W_out, -1)                # (N, K)
            grad_kernel = A.t() @ G_Z                                           # (K, C_out)

        # one return value per forward argument; None for the non-tensor ones
        return grad_x, grad_kernel, None, None, None


class Conv2D(nn.Module):
    """Module wrapper around Conv2DFunc (kernel stored as a (K, C_out) matrix)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.kernel_size = to_pair(kernel_size)
        self.stride, self.padding = to_pair(stride), to_pair(padding)
        K = in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.kernel = nn.Parameter(torch.empty(K, out_channels))
        bound = 1.0 / math.sqrt(K)               # same scale as the default Conv2d init
        nn.init.uniform_(self.kernel, -bound, bound)

    def forward(self, x):
        return Conv2DFunc.apply(x, self.kernel, self.kernel_size, self.stride, self.padding)


def matrix_to_weight(W, in_channels, kernel_size):
    """(K, C_out) matrix -> (C_out, C_in, K_h, K_w) tensor as used by F.conv2d."""
    return W.t().reshape(W.shape[1], in_channels, *kernel_size)


def main():
    torch.manual_seed(0)

    # 1) forward and gradients against F.conv2d (double precision)
    for size, C, O, ks, stride, padding in [((7, 7), 3, 4, (3, 3), 2, 1),
                                            ((6, 9), 2, 5, (3, 2), 1, 0),
                                            ((8, 10), 1, 6, (3, 5), (2, 1), (1, 2))]:
        x = torch.randn(2, C, *size, dtype=torch.double, requires_grad=True)
        W = torch.randn(C * ks[0] * ks[1], O, dtype=torch.double, requires_grad=True)

        y = Conv2DFunc.apply(x, W, ks, stride, padding)
        theta = matrix_to_weight(W, C, ks).detach().requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        y_ref = F.conv2d(x_ref, theta, stride=stride, padding=padding)

        G = torch.randn_like(y)
        (y * G).sum().backward()
        (y_ref * G).sum().backward()

        fwd_ok = torch.allclose(y, y_ref)
        dx_ok = torch.allclose(x.grad, x_ref.grad)
        dW_ok = torch.allclose(W.grad, theta.grad.reshape(O, -1).t())
        print(f"input={size} kernel={ks} stride={stride} padding={padding}: "
              f"forward {fwd_ok}, dX {dx_ok}, dW {dW_ok}")
        assert fwd_ok and dx_ok and dW_ok

    # 2) gradcheck on both differentiable inputs
    x = torch.randn(2, 2, 5, 5, dtype=torch.double, requires_grad=True)
    W = torch.randn(2 * 3 * 2, 3, dtype=torch.double, requires_grad=True)
    ok = torch.autograd.gradcheck(Conv2DFunc.apply, (x, W, (3, 2), 2, 1))
    print("gradcheck:", ok)

    # 3) Module version on a 16x3x32x32 batch, compared with the Function
    layer = Conv2D(3, 16, kernel_size=3, stride=1, padding=1)
    batch = torch.randn(16, 3, 32, 32)
    out_module = layer(batch)
    out_func = Conv2DFunc.apply(batch, layer.kernel, (3, 3), 1, 1)
    print("module == function:", torch.allclose(out_module, out_func),
          "| output shape:", tuple(out_module.shape))


if __name__ == "__main__":
    main()
