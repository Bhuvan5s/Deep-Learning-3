"""Question 15: choose N so that the variable-resolution network has about as many
parameters as the fixed-resolution network.

Fixed network:    160 + 4 640 + 18 496 + 5 770           = 29 066
Variable network: 160 + 4 640 + (288 N + N) + (10 N + 10) = 4 810 + 299 N

The number of parameters does not depend on the input resolution, so any input size works
for the check below. Needs no data.

Run:  python q15_param_count.py
"""
import torch

from model import FixedResCNN, VarResCNN, count_parameters


def main():
    fixed = FixedResCNN()
    n_fixed = count_parameters(fixed)
    print("fixed network parameters:", n_fixed)

    # formula versus counting
    for N in (64, 81):
        counted = count_parameters(VarResCNN(N))
        assert counted == 4810 + 299 * N, (counted, 4810 + 299 * N)
    print("count == 4810 + 299 N for N = 64 and N = 81")
    print(f"N = 64 would give {count_parameters(VarResCNN(64))} parameters (fewer than the fixed network)")

    best_N = min(range(1, 200), key=lambda N: abs(count_parameters(VarResCNN(N)) - n_fixed))
    n_var = count_parameters(VarResCNN(best_N))
    print(f"exact solution of 4810 + 299 N = {n_fixed}: N = {(n_fixed - 4810) / 299:.2f}")
    print(f"best integer N = {best_N}: {n_var} parameters, difference {n_var - n_fixed}")
    assert best_N == 81 and n_var == 29029

    # the count does not depend on the resolution: the same model runs on all three sizes
    model = VarResCNN(best_N)
    with torch.no_grad():
        for r in (32, 48, 64):
            out = model(torch.zeros(2, 1, r, r))
            assert out.shape == (2, 10)
    print("VarResCNN runs on 32x32, 48x48 and 64x64 inputs and returns (batch, 10)")


if __name__ == "__main__":
    main()
