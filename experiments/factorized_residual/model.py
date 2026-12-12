"""Residual CNN with low-rank convolution weights."""

import torch
from torch import nn


class FactorizedConv(nn.Module):
    def __init__(self, inputs, outputs, rank, stride=1):
        super().__init__()
        self.spatial = nn.Conv2d(inputs, rank, 3, stride=stride, padding=1, bias=False)
        self.pointwise = nn.Conv2d(rank, outputs, 1, bias=False)

    def forward(self, features):
        return self.pointwise(self.spatial(features))


def residual_conv(inputs, outputs, stride=1, rank=None):
    if rank is not None:
        return FactorizedConv(inputs, outputs, rank, stride)
    return nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False)


class FactorizedResidualBlock(nn.Module):
    def __init__(self, channels, rank):
        super().__init__()
        self.convolutions = nn.Sequential(
            residual_conv(channels, channels, rank=rank),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            residual_conv(channels, channels, rank=rank),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, inputs):
        return self.activation(inputs + self.convolutions(inputs))


def factorized_stage(inputs, channels, stride, depth, rank=None, transition_rank=None):
    return nn.Sequential(
        residual_conv(inputs, channels, stride, transition_rank),
        nn.BatchNorm2d(channels),
        nn.SiLU(inplace=True),
        *(FactorizedResidualBlock(channels, rank) for _ in range(depth)),
    )


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            factorized_stage(1, 32, 1, 2),
            factorized_stage(32, 64, 2, 3, rank=24),
            factorized_stage(64, 128, 2, 3, rank=32, transition_rank=32),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(nn.Dropout(.15), nn.Linear(128 * 2 * 2, num_classes))

    def forward(self, inputs):
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected input shape [N, 1, 28, 28].')
        return self.classifier(torch.flatten(self.features(inputs), 1))
