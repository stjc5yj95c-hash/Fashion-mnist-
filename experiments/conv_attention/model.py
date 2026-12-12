"""A compact CNN with attention over the 7-by-7 feature grid."""

import torch
from torch import nn


def convolution(input_channels, output_channels, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1,
                  groups=groups, bias=False),
        nn.BatchNorm2d(output_channels),
        nn.SiLU(inplace=True),
    )


class AttentionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, tokens):
        normalized = self.attention_norm(tokens)
        attention, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + attention
        return tokens + self.feedforward(tokens)


class TinyFashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        width = 80
        self.features = nn.Sequential(
            convolution(1, 32),
            convolution(32, 32, groups=4),
            convolution(32, 56, stride=2),
            convolution(56, 56, groups=4),
            convolution(56, width, stride=2, groups=4),
        )
        self.positions = nn.Parameter(torch.empty(1, 49, width))
        nn.init.normal_(self.positions, std=0.02)
        self.blocks = nn.Sequential(AttentionBlock(width), AttentionBlock(width), nn.LayerNorm(width))
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Linear(4 * width, num_classes)

    def forward(self, inputs):
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected input shape [N, 1, 28, 28].')
        features = self.features(inputs)
        tokens = features.flatten(2).transpose(1, 2)
        tokens = self.blocks(tokens + self.positions.to(dtype=tokens.dtype))
        spatial = tokens.transpose(1, 2).reshape_as(features)
        return self.classifier(self.pool(spatial).flatten(1))
