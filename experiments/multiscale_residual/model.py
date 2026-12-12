"""A small residual CNN that classifies from two spatial resolutions."""

import torch
from torch import nn


def conv_norm(inputs, outputs, kernel_size=3, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size, stride=stride,
                  padding=kernel_size // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs),
    )


class ResidualUnit(nn.Module):
    def __init__(self, channels, groups=1, final_kernel=3):
        super().__init__()
        self.convolutions = nn.Sequential(
            conv_norm(channels, channels, groups=groups),
            nn.SiLU(inplace=True),
            conv_norm(channels, channels, kernel_size=final_kernel),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, features):
        return self.activation(features + self.convolutions(features))


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            conv_norm(1, 32),
            nn.SiLU(inplace=True),
            ResidualUnit(32),
        )
        self.middle = nn.Sequential(
            conv_norm(32, 48, stride=2),
            nn.SiLU(inplace=True),
            ResidualUnit(48, groups=2),
            ResidualUnit(48, groups=2),
        )
        self.deep = nn.Sequential(
            conv_norm(48, 64, stride=2, groups=2),
            nn.SiLU(inplace=True),
            ResidualUnit(64, groups=2, final_kernel=1),
        )
        self.middle_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.deep_pool = nn.AdaptiveMaxPool2d((2, 2))
        self.classifier = nn.Linear((48 + 64) * 4, num_classes)

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected input shape [N, 1, 28, 28].')
        middle_features = self.middle(self.stem(images))
        deep_features = self.deep(middle_features)
        details = torch.flatten(self.middle_pool(middle_features), 1)
        shapes = torch.flatten(self.deep_pool(deep_features), 1)
        return self.classifier(torch.cat((details, shapes), dim=1))
