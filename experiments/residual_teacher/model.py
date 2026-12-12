"""Residual CNN used solely to provide training targets for the compact model."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, inputs):
        return self.activation(inputs + self.convolutions(inputs))


def stage(input_channels, channels, stride, depth):
    return nn.Sequential(
        nn.Conv2d(input_channels, channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.SiLU(inplace=True),
        *(ResidualBlock(channels) for _ in range(depth)),
    )


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            stage(1, 32, 1, 2),
            stage(32, 64, 2, 3),
            stage(64, 128, 2, 3),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.15), nn.Linear(128 * 2 * 2, num_classes))

    def forward(self, inputs):
        return self.classifier(torch.flatten(self.features(inputs), 1))
