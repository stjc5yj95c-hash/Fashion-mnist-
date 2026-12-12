"""Fashion-MNIST CNN with 32/64 channels, a shortcut, and 2×2 pooling."""
import torch
from torch import nn


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.activation = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Linear(64 * 2 * 2, num_classes)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected input shape [N, 1, 28, 28].")
        features = self.stem(x)
        # Match the 64 output channels without adding trainable parameters.
        shortcut = torch.cat((features, torch.zeros_like(features)), dim=1)
        features = self.activation(self.conv(features) + shortcut)
        return self.classifier(torch.flatten(self.pool(features), 1))
