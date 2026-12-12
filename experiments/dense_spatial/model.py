"""Dense CNN that retains intermediate features from three spatial resolutions."""

import torch
from torch import nn


class DenseLayer(nn.Module):
    def __init__(self, inputs, growth):
        super().__init__()
        self.transform = nn.Sequential(
            nn.BatchNorm2d(inputs),
            nn.SiLU(inplace=True),
            nn.Conv2d(inputs, growth, 3, padding=1, bias=False),
        )

    def forward(self, features):
        return torch.cat((features, self.transform(features)), dim=1)


def dense_stage(inputs, growth, depth):
    return nn.Sequential(*(DenseLayer(inputs + index * growth, growth) for index in range(depth)))


def transition(inputs, outputs):
    return nn.Sequential(
        nn.BatchNorm2d(inputs),
        nn.SiLU(inplace=True),
        nn.Conv2d(inputs, outputs, 1, bias=False),
        nn.AvgPool2d(2),
    )


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Conv2d(1, 28, 3, padding=1, bias=False)
        self.detail = dense_stage(28, 16, 3)
        self.middle = nn.Sequential(transition(76, 40), dense_stage(40, 16, 4))
        self.deep = nn.Sequential(transition(104, 56), dense_stage(56, 20, 4))
        self.detail_pool = nn.AdaptiveAvgPool2d(2)
        self.deep_pool = nn.AdaptiveAvgPool2d(3)
        self.detail_projection = nn.Sequential(nn.BatchNorm2d(76), nn.Conv2d(76, 24, 1, bias=False))
        self.deep_projection = nn.Sequential(nn.BatchNorm2d(136), nn.Conv2d(136, 80, 1, bias=False))
        self.classifier = nn.Linear(24 * 4 + 80 * 9, num_classes)

    def forward(self, inputs):
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected input shape [N, 1, 28, 28].')
        detail = self.detail(self.stem(inputs))
        deep = self.deep(self.middle(detail))
        local = self.detail_pool(self.detail_projection(detail)).flatten(1)
        full = self.deep_pool(self.deep_projection(deep)).flatten(1)
        return self.classifier(torch.cat((local, full), dim=1))
