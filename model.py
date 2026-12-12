"""Tiny CPU-friendly CNN for Fashion-MNIST. Input: [N, 1, 28, 28]."""
import torch
from torch import nn


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),              # 28 -> 14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected input shape [N, 1, 28, 28].")
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
