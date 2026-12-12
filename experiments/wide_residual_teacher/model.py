"""Wider version of the residual training teacher."""

import torch
from torch import nn

from experiments.residual_teacher.model import stage


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            stage(1, 48, 1, 2), stage(48, 96, 2, 3), stage(96, 192, 2, 3),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(nn.Dropout(.15), nn.Linear(192 * 4, num_classes))

    def forward(self, inputs):
        return self.classifier(torch.flatten(self.features(inputs), 1))
