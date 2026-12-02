"""Question 11: global max pool and global mean pool in one line each.

Run:  python q11_global_pooling.py
"""
import torch


def main():
    torch.manual_seed(0)
    x = torch.randn(4, 16, 13, 9)                      # (b, c, h, w)

    global_max = x.amax(dim=(2, 3))                    # (b, c)
    global_mean = x.mean(dim=(2, 3))                   # (b, c)

    print("global max :", tuple(global_max.shape))
    print("global mean:", tuple(global_mean.shape))
    assert global_max.shape == global_mean.shape == (4, 16)

    # reference: flatten h and w, then reduce
    flat = x.flatten(start_dim=2)                      # (b, c, h*w)
    assert torch.equal(global_max, flat.max(dim=2).values)
    assert torch.allclose(global_mean, flat.mean(dim=2))
    print("results equal the flatten-then-reduce versions: True")

    # the output shape does not depend on the resolution
    for h, w in [(4, 4), (6, 6), (8, 8), (13, 9)]:
        y = torch.randn(4, 16, h, w)
        assert y.amax(dim=(2, 3)).shape == y.mean(dim=(2, 3)).shape == (4, 16)
    print("shape (b, c) for every resolution: True")


if __name__ == "__main__":
    main()
