"""Baseline CNN for MNIST (Question 8), reused in Question 9."""
import torch.nn as nn


class BaselineCNN(nn.Module):
    """Three blocks of Conv(3x3, stride 1, padding 1) + ReLU + MaxPool(2, 2),
    followed by flatten and a linear classifier.

    Shapes: (B,1,28,28) -> (B,16,14,14) -> (B,32,7,7) -> (B,64,3,3)
            -> flatten (B,576) -> logits (B,10)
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
        x = self.features(x)
        return self.classifier(x.flatten(start_dim=1))  # logits; no softmax
