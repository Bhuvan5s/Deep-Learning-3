"""Networks for Part 3: the fixed-resolution baseline and the variable-resolution CNN."""
import torch.nn as nn


class FixedResCNN(nn.Module):
    """The network of Question 8, for 28x28 inputs (Questions 12 and 17).

    (B,1,28,28) -> (B,16,14,14) -> (B,32,7,7) -> (B,64,3,3) -> flatten 576 -> 10.
    Parameters: 160 + 4 640 + 18 496 + 5 770 = 29 066.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Linear(64 * 3 * 3, 10)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(start_dim=1))


class VarResCNN(nn.Module):
    """Variable-resolution network (Questions 14-17).

    Three conv blocks (16, 32, N channels, each Conv 3x3 / stride 1 / padding 1, ReLU,
    2x2 max pool), a global pooling over height and width, and Linear(N, 10).
    For 32x32 input: (B,N,4,4) -> pool -> (B,N); for 64x64 input: (B,N,8,8) -> (B,N).
    Parameters: 160 + 4 640 + 289 N + 10 N + 10 = 4 810 + 299 N.
    """

    def __init__(self, n_channels=81, pooling="max"):
        super().__init__()
        assert pooling in ("max", "mean")
        self.pooling = pooling
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, n_channels, 3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Linear(n_channels, 10)

    def forward(self, x):
        x = self.features(x)                                   # (B, N, h, w), any h and w
        if self.pooling == "max":
            x = x.amax(dim=(2, 3))                             # global max pool  -> (B, N)
        else:
            x = x.mean(dim=(2, 3))                             # global mean pool -> (B, N)
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
